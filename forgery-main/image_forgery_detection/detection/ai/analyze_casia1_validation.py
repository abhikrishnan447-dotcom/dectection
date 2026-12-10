"""Validation-only threshold selection, group bootstrap, and error export."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .casia1_data import Casia1Dataset, read_manifest
from .mobilenetv2 import CLASS_NAMES, IMAGE_SIZE, build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "trained_models" / "casia1-mobilenetv2" / "best_model.pt"
DEFAULT_MANIFEST = PROJECT_ROOT / "training_data" / "casia1" / "manifest.csv"
DEFAULT_DATA_ROOT = Path(r"D:\downloads\CASIA 1.0 dataset")


def _confusion_metrics(scores, labels, threshold):
    predictions = scores >= threshold
    positive = labels == 1
    negative = labels == 0
    tp = int(np.logical_and(predictions, positive).sum())
    fp = int(np.logical_and(predictions, negative).sum())
    tn = int(np.logical_and(~predictions, negative).sum())
    fn = int(np.logical_and(~predictions, positive).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "threshold": float(threshold),
        "precision_forged": precision,
        "recall_forged": recall,
        "specificity_genuine": specificity,
        "f1_forged": f1,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }


def _threshold_candidates(scores):
    return np.unique(np.concatenate(([0.0], scores.astype(np.float64), [1.000000000001])))


def _choose_threshold(scores, labels, target_recall):
    eligible = []
    for threshold in _threshold_candidates(scores):
        metrics = _confusion_metrics(scores, labels, threshold)
        if metrics["recall_forged"] >= target_recall:
            eligible.append(metrics)
    if not eligible:
        raise ValueError("No threshold satisfies the requested recall on this sample.")
    # The request is highest precision among thresholds meeting recall; tie-break
    # with the higher threshold to produce fewer positive predictions.
    return max(eligible, key=lambda item: (item["precision_forged"], item["threshold"]))


def _bootstrap_by_group(scores, labels, groups, target_recall, iterations, seed):
    indices_by_group = {}
    for index, group in enumerate(groups):
        indices_by_group.setdefault(group, []).append(index)
    group_names = sorted(indices_by_group)
    if len(group_names) < 2:
        return {"available": False, "reason": "Fewer than two validation source groups."}

    rng = np.random.default_rng(seed)
    threshold_rows = []
    rejected_resamples = 0
    attempts = 0
    maximum_attempts = max(iterations * 20, iterations)
    while len(threshold_rows) < iterations and attempts < maximum_attempts:
        attempts += 1
        sampled_groups = rng.choice(group_names, size=len(group_names), replace=True)
        indices = np.fromiter(
            (index for group in sampled_groups for index in indices_by_group[group]),
            dtype=np.int64,
        )
        if len(np.unique(labels[indices])) < 2:
            rejected_resamples += 1
            continue
        selected = _choose_threshold(scores[indices], labels[indices], target_recall)
        threshold_rows.append(selected)

    if not threshold_rows:
        return {
            "available": False,
            "reason": "No bootstrap replicate contained both classes.",
            "attempts": attempts,
        }

    def interval(key):
        values = np.asarray([row[key] for row in threshold_rows], dtype=np.float64)
        return {
            "median": float(np.quantile(values, 0.5)),
            "p2_5": float(np.quantile(values, 0.025)),
            "p97_5": float(np.quantile(values, 0.975)),
        }

    return {
        "available": True,
        "method": "Resample validation source_groups with replacement; keep each group's rows together.",
        "iterations": len(threshold_rows),
        "requested_iterations": iterations,
        "rejected_resamples_missing_a_class": rejected_resamples,
        "seed": seed,
        "source_group_count": len(group_names),
        "threshold_interval": interval("threshold"),
        "selected_precision_interval": interval("precision_forged"),
        "selected_recall_interval": interval("recall_forged"),
        "selected_specificity_interval": interval("specificity_genuine"),
        "selected_f1_interval": interval("f1_forged"),
        "note": "Intervals describe threshold-selection variability on this validation set; they are not independent performance confidence intervals.",
    }


def _predict_validation(checkpoint_path, manifest_path, data_root, batch_size, workers):
    rows = read_manifest(manifest_path)
    dataset = Casia1Dataset(rows, data_root, "validation", training=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "torchvision-mobilenet_v2-casia1-binary-v1":
        raise ValueError("Unsupported CASIA MobileNetV2 checkpoint architecture.")
    if checkpoint.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Checkpoint class order does not match the CASIA loader.")
    if int(checkpoint.get("image_size", 0)) != IMAGE_SIZE:
        raise ValueError("Checkpoint image size differs from the validation preprocessing.")
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    scores, labels = [], []
    with torch.inference_mode():
        for images, batch_labels, _ in loader:
            probabilities = torch.softmax(model(images), dim=1)[:, 1]
            scores.extend(probabilities.tolist())
            labels.extend(batch_labels.tolist())

    if len(scores) != len(dataset.rows):
        raise RuntimeError("Validation prediction count does not match the manifest.")
    return (
        np.asarray(scores, dtype=np.float64),
        np.asarray(labels, dtype=np.int64),
        dataset.rows,
        checkpoint,
    )


def analyze(args):
    if not 0.0 < args.target_forged_recall <= 1.0:
        raise ValueError("Target forged recall must be greater than 0 and at most 1.")
    if args.bootstrap_iterations < 0:
        raise ValueError("Bootstrap iterations cannot be negative.")
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing analysis output: {output_dir}")

    scores, labels, rows, checkpoint = _predict_validation(
        args.checkpoint, args.manifest, args.data_root, args.batch_size, args.workers
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    default_metrics = _confusion_metrics(scores, labels, 0.5)
    selected = _choose_threshold(scores, labels, args.target_forged_recall)
    sweep = [
        _confusion_metrics(scores, labels, threshold)
        for threshold in _threshold_candidates(scores)
    ]

    with (output_dir / "threshold_sweep.csv").open("w", encoding="utf-8", newline="") as target:
        fields = [
            "threshold", "precision_forged", "recall_forged", "specificity_genuine",
            "f1_forged", "true_negative", "false_positive", "false_negative", "true_positive",
        ]
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for item in sorted(sweep, key=lambda row: row["threshold"], reverse=True):
            writer.writerow({key: item[key] for key in fields})

    errors_path = output_dir / "validation_errors_at_0_5.csv"
    with errors_path.open("w", encoding="utf-8-sig", newline="") as target:
        fields = ["filename", "true_label", "predicted_label", "forged_score", "source_group", "subtype"]
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for row, score, truth in zip(rows, scores, labels):
            prediction = int(score >= 0.5)
            if prediction == int(truth):
                continue
            writer.writerow({
                "filename": Path(row["image_path"]).name,
                "true_label": CLASS_NAMES[int(truth)],
                "predicted_label": CLASS_NAMES[prediction],
                "forged_score": f"{score:.8f}",
                "source_group": row["source_group"],
                "subtype": row["subgroup"],
            })

    bootstrap = _bootstrap_by_group(
        scores, labels, [row["source_group"] for row in rows],
        args.target_forged_recall, args.bootstrap_iterations, args.seed,
    ) if args.bootstrap_iterations else {"available": False, "reason": "Disabled by configuration."}
    report = {
        "analysis": "CASIA 1.0 MobileNetV2 validation-only threshold analysis",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "manifest": str(Path(args.manifest).resolve()),
        "split": "validation",
        "validation_count": len(rows),
        "class_order": list(CLASS_NAMES),
        "target_forged_recall": args.target_forged_recall,
        "default_threshold_0_5": default_metrics,
        "selected_validation_candidate": selected,
        "threshold_candidate_is_deployed": False,
        "test_split_accessed": False,
        "raw_softmax_is_calibrated_confidence": False,
        "bootstrap": bootstrap,
        "errors_csv": str(errors_path),
    }
    (output_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    candidate = {
        "threshold": selected["threshold"],
        "target_forged_recall": args.target_forged_recall,
        "selected_using": "validation split only",
        "model_version": checkpoint.get("model_version"),
        "candidate_only": True,
        "production_default_changed": False,
        "requires_user_approval_before_deployment": True,
        "metrics": selected,
    }
    (output_dir / "candidate_threshold.json").write_text(
        json.dumps(candidate, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "trained_models" / "casia1-experiments" / "current-validation",
    )
    parser.add_argument("--target-forged-recall", type=float, default=0.80)
    parser.add_argument("--bootstrap-iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    analyze(parser.parse_args())


if __name__ == "__main__":
    main()
