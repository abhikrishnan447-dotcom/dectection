"""Train and once-evaluate a grouped CASIA + CoMoFoD classifier/localizer."""

import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .joint_dataset import (
    JOINT_SPLITS,
    JointImageDataset,
    read_joint_manifest,
)
from .joint_mobilenet_localizer import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    JOINT_CLASS_NAMES,
    JOINT_IMAGE_SIZE,
    JOINT_MODEL_VERSION,
    MobileNetV2Localizer,
    joint_loss,
    set_frozen_batchnorm_eval,
    trainable_heads,
    unfreeze_last_blocks,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "training_data" / "casia-comofod-joint" / "manifest.csv"
DEFAULT_CASIA_ROOT = Path(r"D:\downloads\CASIA 1.0 dataset")
DEFAULT_COMOFOD_ROOT = Path(r"D:\downloads\CoMoFoD_small_v2")
DEFAULT_OUTPUT = PROJECT_ROOT / "trained_models" / "casia-comofod-joint-experiment"


def _loader(dataset, batch_size, workers, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def _class_metrics(records, threshold, filter_fn=None):
    chosen = [row for row in records if filter_fn is None or filter_fn(row)]
    matrix = [[0, 0], [0, 0]]
    for row in chosen:
        truth = int(row["label"])
        predicted = int(row["forged_score"] >= threshold)
        matrix[truth][predicted] += 1
    per_class = {}
    for index, name in enumerate(JOINT_CLASS_NAMES):
        tp = matrix[index][index]
        fp = sum(matrix[row][index] for row in range(2) if row != index)
        fn = sum(matrix[index][column] for column in range(2) if column != index)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        per_class[name] = {
            "support": sum(matrix[index]),
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        }
    tp, fp = matrix[1][1], matrix[0][1]
    tn, fn = matrix[0][0], matrix[1][0]
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "count": len(chosen),
        "threshold": float(threshold),
        "accuracy": (tn + tp) / max(len(chosen), 1),
        "precision_forged": precision,
        "recall_forged": recall,
        "specificity_genuine": specificity,
        "f1_forged": f1,
        "confusion_matrix_actual_rows_genuine_forged_predicted_columns_genuine_forged": matrix,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "per_class": per_class,
    }


def _select_class_threshold(records, target_recall):
    positive = sum(int(row["label"]) == 1 for row in records)
    if positive == 0:
        raise ValueError("Validation data has no forged samples for threshold selection.")
    candidates = sorted({0.0, 1.000001, *(float(row["forged_score"]) for row in records)})
    eligible = [
        _class_metrics(records, threshold)
        for threshold in candidates
        if _class_metrics(records, threshold)["recall_forged"] >= target_recall
    ]
    if not eligible:
        raise ValueError("No validation threshold satisfies the target forged recall.")
    return max(eligible, key=lambda row: (row["precision_forged"], row["threshold"]))


def _mask_metrics(counts):
    tp, fp, fn, tn = (int(counts[key]) for key in ("tp", "fp", "fn", "tn"))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    iou = tp / max(tp + fp + fn, 1)
    return {
        "threshold": counts["threshold"],
        "pixel_precision": precision,
        "pixel_recall": recall,
        "pixel_f1": f1,
        "pixel_iou": iou,
        "pixel_true_positive": tp,
        "pixel_false_positive": fp,
        "pixel_false_negative": fn,
        "pixel_true_negative": tn,
        "forged_image_count": int(counts["forged_images"]),
        "forged_image_mean_dice": counts["dice_sum"] / max(counts["forged_images"], 1),
        "original_image_count": int(counts["original_images"]),
        "original_image_false_positive_fraction": (
            counts["original_fp_pixels"] / max(counts["original_pixels"], 1)
        ),
    }


@torch.inference_mode()
def evaluate(model, loader, device, class_threshold=0.5, mask_thresholds=(0.5,)):
    model.eval()
    totals = Counter()
    rows = []
    mask_counts = {
        float(threshold): {
            "threshold": float(threshold),
            "tp": 0, "fp": 0, "fn": 0, "tn": 0,
            "dice_sum": 0.0, "forged_images": 0, "original_images": 0,
            "original_fp_pixels": 0, "original_pixels": 0,
        }
        for threshold in mask_thresholds
    }
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = torch.as_tensor(batch["label"], device=device, dtype=torch.long)
        masks = batch["mask"].to(device, non_blocking=True)
        mask_valid = torch.as_tensor(batch["mask_valid"], device=device, dtype=torch.bool)
        outputs = model(images)
        logits = outputs["class_logits"]
        classification_sum = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
        totals["class_loss_sum"] += float(classification_sum)
        totals["class_count"] += len(labels)
        scores = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
        labels_cpu = labels.cpu().tolist()
        for index, (score, label) in enumerate(zip(scores, labels_cpu)):
            rows.append({
                "dataset": batch["dataset"][index],
                "filename": batch["filename"][index],
                "case_id": batch["case_id"][index],
                "variant": batch["variant"][index],
                "source_group": batch["source_group"][index],
                "subgroup": batch["subgroup"][index],
                "label": int(label),
                "forged_score": float(score),
            })

        valid_indices = mask_valid.nonzero(as_tuple=False).flatten()
        if len(valid_indices):
            valid_logits = outputs["mask_logits"][valid_indices]
            valid_targets = masks[valid_indices]
            bce_per_image = torch.nn.functional.binary_cross_entropy_with_logits(
                valid_logits, valid_targets, reduction="none"
            ).mean(dim=(1, 2, 3))
            probabilities = torch.sigmoid(valid_logits)
            intersection = (probabilities * valid_targets).sum(dim=(1, 2, 3))
            denominator = probabilities.sum(dim=(1, 2, 3)) + valid_targets.sum(dim=(1, 2, 3))
            dice_loss_per_image = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
            totals["mask_loss_sum"] += float((bce_per_image + dice_loss_per_image).sum())
            totals["mask_count"] += len(valid_indices)

            valid_probabilities = probabilities.detach()
            valid_truth = valid_targets > 0.5
            valid_labels = labels[valid_indices]
            for threshold, counts in mask_counts.items():
                predicted = valid_probabilities >= threshold
                true_positive = torch.logical_and(predicted, valid_truth).sum(dim=(1, 2, 3)).cpu().tolist()
                false_positive = torch.logical_and(predicted, ~valid_truth).sum(dim=(1, 2, 3)).cpu().tolist()
                false_negative = torch.logical_and(~predicted, valid_truth).sum(dim=(1, 2, 3)).cpu().tolist()
                true_negative = torch.logical_and(~predicted, ~valid_truth).sum(dim=(1, 2, 3)).cpu().tolist()
                for index, (tp, fp, fn, tn) in enumerate(zip(
                    true_positive, false_positive, false_negative, true_negative
                )):
                    counts["tp"] += tp
                    counts["fp"] += fp
                    counts["fn"] += fn
                    counts["tn"] += tn
                    if int(valid_labels[index]) == 1:
                        counts["forged_images"] += 1
                        counts["dice_sum"] += 2 * tp / max(2 * tp + fp + fn, 1)
                    else:
                        counts["original_images"] += 1
                        counts["original_fp_pixels"] += fp
                        counts["original_pixels"] += fp + tn

    classification_loss = totals["class_loss_sum"] / max(totals["class_count"], 1)
    localization_loss = totals["mask_loss_sum"] / max(totals["mask_count"], 1)
    result = {
        "count": int(totals["class_count"]),
        "classification_loss": classification_loss,
        "localization_loss": localization_loss,
        "joint_validation_loss": classification_loss + localization_loss,
        "split": next(iter(loader.dataset.rows))["split"] if hasattr(loader.dataset, "rows") and loader.dataset.rows else "unknown",
        "class_metrics": {
            "overall": _class_metrics(rows, class_threshold),
            "by_dataset": {
                dataset: _class_metrics(rows, class_threshold, lambda row, value=dataset: row["dataset"] == value)
                for dataset in sorted({row["dataset"] for row in rows})
            },
            "forged_subgroups": {
                subgroup: _class_metrics(rows, class_threshold, lambda row, value=subgroup: row["subgroup"] == value)
                for subgroup in sorted({row["subgroup"] for row in rows if row["label"] == 1})
            },
        },
        "forged_score_distribution": _score_summary(rows),
        "localization_by_threshold": {
            f"{threshold:.3f}": _mask_metrics(counts)
            for threshold, counts in mask_counts.items()
        },
        "prediction_rows": rows,
    }
    return result


def _score_summary(rows):
    scores = [row["forged_score"] for row in rows]
    summary = {}
    for name, selected in (
        ("all", rows),
        ("actual_genuine", [row for row in rows if row["label"] == 0]),
        ("actual_forged", [row for row in rows if row["label"] == 1]),
    ):
        values = sorted(row["forged_score"] for row in selected)
        if not values:
            summary[name] = {"count": 0}
            continue

        def quantile(fraction):
            index = (len(values) - 1) * fraction
            low = int(index)
            high = min(low + 1, len(values) - 1)
            return values[low] + (values[high] - values[low]) * (index - low)

        summary[name] = {
            "count": len(values),
            "min": values[0],
            "p10": quantile(0.10),
            "p25": quantile(0.25),
            "median": quantile(0.50),
            "p75": quantile(0.75),
            "p90": quantile(0.90),
            "max": values[-1],
        }
    return summary


def _train_epoch(model, loader, optimizer, device, epoch):
    if hasattr(loader.dataset, "set_epoch"):
        loader.dataset.set_epoch(epoch)
    model.train()
    set_frozen_batchnorm_eval(model)
    totals = Counter()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = torch.as_tensor(batch["label"], device=device, dtype=torch.long)
        masks = batch["mask"].to(device, non_blocking=True)
        mask_valid = torch.as_tensor(batch["mask_valid"], device=device, dtype=torch.bool)
        outputs = model(images)
        loss, class_loss, mask_loss = joint_loss(outputs, labels, masks, mask_valid)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        totals["joint_sum"] += float(loss.detach()) * len(labels)
        totals["class_sum"] += float(class_loss.detach()) * len(labels)
        totals["image_count"] += len(labels)
        if bool(mask_valid.any()):
            totals["mask_sum"] += float(mask_loss.detach()) * int(mask_valid.sum())
            totals["mask_count"] += int(mask_valid.sum())
    return {
        "train_joint_loss": totals["joint_sum"] / max(totals["image_count"], 1),
        "train_classification_loss": totals["class_sum"] / max(totals["image_count"], 1),
        "train_localization_loss": totals["mask_sum"] / max(totals["mask_count"], 1),
    }


def _write_predictions(path, rows, threshold):
    fields = [
        "dataset", "filename", "case_id", "variant", "source_group", "subgroup",
        "true_label", "predicted_label", "forged_score",
    ]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "dataset": row["dataset"],
                "filename": row["filename"],
                "case_id": row["case_id"],
                "variant": row["variant"],
                "source_group": row["source_group"],
                "subgroup": row["subgroup"],
                "true_label": JOINT_CLASS_NAMES[row["label"]],
                "predicted_label": JOINT_CLASS_NAMES[int(row["forged_score"] >= threshold)],
                "forged_score": f"{row['forged_score']:.8f}",
            })


def train(args):
    if not 0 < args.target_forged_recall <= 1:
        raise ValueError("Target forged recall must be greater than 0 and at most 1.")
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment output: {output_dir}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing to switch devices silently.")
    device = torch.device(args.device)

    rows = read_joint_manifest(args.manifest)
    train_dataset = JointImageDataset(
        rows, "train", args.casia_root, args.comofod_root, args.image_size,
        training=True, variant_mode="sample", seed=args.seed,
    )
    validation_base_dataset = JointImageDataset(
        rows, "validation", args.casia_root, args.comofod_root, args.image_size,
        training=False, variant_mode="base", seed=args.seed,
    )
    validation_full_dataset = JointImageDataset(
        rows, "validation", args.casia_root, args.comofod_root, args.image_size,
        training=False, variant_mode="all", seed=args.seed,
    )
    test_full_dataset = JointImageDataset(
        rows, "test", args.casia_root, args.comofod_root, args.image_size,
        training=False, variant_mode="all", seed=args.seed,
    )
    train_loader = _loader(train_dataset, args.batch_size, args.workers, shuffle=True)
    validation_base_loader = _loader(validation_base_dataset, args.batch_size, args.workers)
    validation_full_loader = _loader(validation_full_dataset, args.batch_size, args.workers)
    test_loader = _loader(test_full_dataset, args.batch_size, args.workers)

    model = MobileNetV2Localizer(pretrained=not args.no_pretrained).to(device)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    trainable_heads(model)

    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "architecture": "torchvision-mobilenet_v2-compact-depthwise-unet-v2",
        "model_version": JOINT_MODEL_VERSION,
        "classes": list(JOINT_CLASS_NAMES),
        "input_size": args.image_size,
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "image_preprocessing": "EXIF transpose; aspect-preserving bilinear resize and center-pad to square RGB.",
        "training_augmentation": [
            "horizontal flip p=0.50; mirrored in mask",
            "vertical flip p=0.15; mirrored in mask",
            "rotation uniformly sampled from -5 to +5 degrees with nearest-neighbor mask interpolation",
            "brightness factor uniformly sampled from 0.97 to 1.03",
        ],
        "mask_preprocessing": "CoMoFoD B mask grayscale threshold >=128; nearest-neighbor resize/pad; originals have zero masks.",
        "classification_threshold_default": 0.5,
        "localization_threshold_default": 0.5,
        "dataset_manifest": str(Path(args.manifest).resolve()),
        "casia_data_root": str(Path(args.casia_root).resolve()),
        "comofod_data_root": str(Path(args.comofod_root).resolve()),
        "casia_test_included": False,
        "comofod_source_group_policy": "Exact SHA-256 of base original groups all case IDs and variants; entire group assigned to one split.",
        "pretrained_weights": "MobileNet_V2_Weights.DEFAULT" if not args.no_pretrained else "not used by explicit option",
        "seed": args.seed,
        "batch_size": args.batch_size,
        "head_epochs": args.head_epochs,
        "finetune_epochs": args.finetune_epochs,
        "unfrozen_last_feature_blocks": args.unfreeze_blocks,
        "patience": args.patience,
        "head_lr": args.head_lr,
        "finetune_lr": args.finetune_lr,
        "selection_metric": "minimum validation classification cross-entropy + localization BCE/Dice loss on BASE variants.",
        "classification_threshold_policy": f"Validation-only threshold maximizing forged precision with recall >= {args.target_forged_recall:.3f}; candidate only, not deployed.",
        "localization_threshold_policy": "Validation full-variant pixel F1 grid search; candidate only, not deployed.",
        "test_policy": "After checkpoint and both thresholds are fixed from train/validation only, evaluate the held-out CoMoFoD source-group test split once. CASIA test split is excluded.",
        "localization_supervision": "CoMoFoD only. CASIA 1.0 has no Gt masks and contributes classification loss only.",
        "training_variant_sampling": "One shared original/forged postprocessing variant per CoMoFoD case per epoch.",
        "training_loss": "Binary cross-entropy classification + mask BCE + soft Dice; no class weighting or sampler.",
        "confidence_note": "Raw softmax score is not calibrated confidence.",
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    checkpoint_path = output_dir / "best_model.pt"
    history = []
    best_joint_val_loss = float("inf")
    stale_epochs = 0
    phase_settings = [
        ("heads_frozen_encoder", args.head_epochs, args.head_lr, 0),
        ("fine_tune_last_blocks", args.finetune_epochs, args.finetune_lr, args.unfreeze_blocks),
    ]
    for phase, epoch_count, learning_rate, unfreeze_count in phase_settings:
        if epoch_count <= 0:
            continue
        if unfreeze_count:
            unfreeze_last_blocks(model, unfreeze_count)
            trainable_heads(model)
        optimizer_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(optimizer_parameters, lr=learning_rate, weight_decay=1e-4)
        for phase_epoch in range(1, epoch_count + 1):
            started = time.monotonic()
            global_epoch = len(history) + 1
            train_metrics = _train_epoch(model, train_loader, optimizer, device, global_epoch)
            validation = evaluate(
                model, validation_base_loader, device,
                class_threshold=0.5, mask_thresholds=(0.5,),
            )
            row = {
                "phase": phase,
                "epoch": phase_epoch,
                "global_epoch": global_epoch,
                **train_metrics,
                "validation_joint_loss": validation["joint_validation_loss"],
                "validation_classification_loss": validation["classification_loss"],
                "validation_localization_loss": validation["localization_loss"],
                "validation_accuracy": validation["class_metrics"]["overall"]["accuracy"],
                "validation_precision_forged": validation["class_metrics"]["overall"]["precision_forged"],
                "validation_recall_forged": validation["class_metrics"]["overall"]["recall_forged"],
                "validation_f1_forged": validation["class_metrics"]["overall"]["f1_forged"],
                "validation_confusion_matrix": validation["class_metrics"]["overall"]["confusion_matrix_actual_rows_genuine_forged_predicted_columns_genuine_forged"],
                "validation_subgroup_metrics": validation["class_metrics"]["forged_subgroups"],
                "validation_score_distribution": validation["forged_score_distribution"],
                "validation_localization_metrics_at_0_5": validation["localization_by_threshold"]["0.500"],
                "seconds": round(time.monotonic() - started, 1),
            }
            history.append(row)
            print(json.dumps(row), flush=True)

            if validation["joint_validation_loss"] < best_joint_val_loss:
                best_joint_val_loss = validation["joint_validation_loss"]
                stale_epochs = 0
                checkpoint = {
                    **config,
                    "state_dict": {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    },
                    "best_validation_joint_loss": best_joint_val_loss,
                    "selected_phase": phase,
                    "selected_epoch": phase_epoch,
                    "selected_global_epoch": global_epoch,
                }
                torch.save(checkpoint, checkpoint_path)
            else:
                stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping after {stale_epochs} non-improving validation epoch(s).", flush=True)
                break
        if stale_epochs >= args.patience:
            break
    if not checkpoint_path.is_file():
        raise RuntimeError("No validation-selected checkpoint was produced.")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    validation_base = evaluate(model, validation_base_loader, device, mask_thresholds=(0.5,))
    class_candidate = _select_class_threshold(
        validation_base["prediction_rows"], args.target_forged_recall
    )
    full_thresholds = [round(value / 100, 2) for value in range(10, 91, 5)]
    validation_full = evaluate(
        model,
        validation_full_loader,
        device,
        class_threshold=class_candidate["threshold"],
        mask_thresholds=full_thresholds,
    )
    mask_candidates = list(validation_full["localization_by_threshold"].values())
    selected_mask = max(
        mask_candidates,
        key=lambda item: (item["pixel_f1"], item["threshold"]),
    )
    candidate_thresholds = {
        "classification": {
            "threshold": class_candidate["threshold"],
            "target_forged_recall": args.target_forged_recall,
            "metrics_on_base_validation_rows": class_candidate,
        },
        "localization": {
            "threshold": selected_mask["threshold"],
            "selection_metric": "maximum aggregate validation pixel F1 across all CoMoFoD paired variants",
            "metrics_on_full_validation_variants": selected_mask,
        },
        "validation_only": True,
        "production_default_changed": False,
        "requires_user_approval_before_deployment": True,
        "raw_softmax_is_calibrated_confidence": False,
    }
    (output_dir / "candidate_thresholds.json").write_text(
        json.dumps(candidate_thresholds, indent=2), encoding="utf-8"
    )

    _write_predictions(
        output_dir / "validation_predictions.csv",
        validation_base["prediction_rows"],
        class_candidate["threshold"],
    )
    validation_full_summary = {
        key: value for key, value in validation_full.items() if key != "prediction_rows"
    }
    (output_dir / "validation_full_metrics.json").write_text(
        json.dumps(validation_full_summary, indent=2), encoding="utf-8"
    )

    # The held-out CoMoFoD test is accessed only after checkpoint/threshold selection.
    test_metrics = evaluate(
        model,
        test_loader,
        device,
        class_threshold=class_candidate["threshold"],
        mask_thresholds=(selected_mask["threshold"],),
    )
    test_summary = {
        key: value for key, value in test_metrics.items() if key != "prediction_rows"
    }
    test_summary["test_protocol"] = {
        "split": "CoMoFoD test only",
        "source_group_count": len({row["source_group"] for row in rows if row["dataset"] == "comofod" and row["split"] == "test"}),
        "casia_test_files_opened": False,
        "evaluated_once_after_validation_thresholds_locked": True,
        "test_used_for_training_or_selection": False,
    }
    (output_dir / "test_metrics.json").write_text(
        json.dumps(test_summary, indent=2), encoding="utf-8"
    )
    _write_predictions(output_dir / "test_predictions.csv", test_metrics["prediction_rows"], class_candidate["threshold"])
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(json.dumps({
        "checkpoint": str(checkpoint_path),
        "candidate_thresholds": candidate_thresholds,
        "test_metrics": test_summary,
        "test_predictions": str(output_dir / "test_predictions.csv"),
    }, indent=2), flush=True)
    return test_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--casia-root", type=Path, default=DEFAULT_CASIA_ROOT)
    parser.add_argument("--comofod-root", type=Path, default=DEFAULT_COMOFOD_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--image-size", type=int, default=JOINT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--unfreeze-blocks", type=int, default=3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--head-lr", type=float, default=0.001)
    parser.add_argument("--finetune-lr", type=float, default=0.00003)
    parser.add_argument("--target-forged-recall", type=float, default=0.80)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    if args.image_size < 128 or args.image_size > 1024:
        parser.error("image-size must be between 128 and 1024.")
    if args.batch_size < 1 or args.threads < 1 or args.patience < 1:
        parser.error("batch-size, threads, and patience must be positive.")
    if args.head_epochs + args.finetune_epochs < 1:
        parser.error("At least one training epoch must be enabled.")
    if not 1 <= args.unfreeze_blocks <= 18:
        parser.error("unfreeze-blocks must be between 1 and 18.")
    train(args)


if __name__ == "__main__":
    main()
