"""Train and evaluate the multi-task forgery classifier/localizer."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ForensicsDataset, assign_group_splits, class_counts, read_manifest, validate_group_splits, write_manifest
from .network import CLASS_NAMES, MultiTaskForensicsNet, MultiTaskForensicsNetV2
from .training import (
    choose_confidence_thresholds,
    choose_mask_threshold,
    evaluate,
    fit_temperature,
    multitask_loss,
    selective_metrics,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="DEFACTO-normalized manifest CSV")
    parser.add_argument("--data-root", type=Path, required=True, help="Root for paths in image_path/mask_path")
    parser.add_argument("--output-dir", type=Path, default=Path("trained_models/doctored-image"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--arch", choices=("v2", "v1"), default="v2", help="Network architecture version")
    parser.add_argument("--no-ela", action="store_true", help="Disable JPEG ELA channels (v2 only)")
    parser.add_argument("--minimum-precision", type=float, default=0.90,
                        help="Validation precision target for each class before showing a definitive result")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2147483647)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _check_classes(rows):
    for split in ("train", "validation", "test"):
        present = set(class_counts(rows, split))
        missing = [name for name in CLASS_NAMES if name not in present]
        if missing:
            raise ValueError(f"The {split} split is missing class(es): {', '.join(missing)}")


def _class_weights(rows, device):
    counts = class_counts(rows, "train")
    values = torch.tensor([counts.get(name, 0) for name in CLASS_NAMES], dtype=torch.float32, device=device)
    if torch.any(values == 0):
        raise ValueError("Every class must have training examples.")
    weights = values.sum() / (len(CLASS_NAMES) * values)
    return weights / weights.mean()


def _json_metrics(metrics):
    return {
        key: value
        for key, value in metrics.items()
        if key not in {"logits", "targets"}
    }


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 128:
        raise SystemExit("epochs/batch-size must be positive and image-size must be at least 128.")
    if not 0 < args.minimum_precision < 1:
        raise SystemExit("minimum-precision must be between 0 and 1.")
    set_seed(args.seed)

    rows = read_manifest(args.manifest)
    if any(row["split"] for row in rows) and not all(row["split"] for row in rows):
        raise SystemExit("Either every manifest row must have a split or none may have one.")
    if not any(row["split"] for row in rows):
        rows = assign_group_splits(rows, seed=args.seed)
        split_path = args.output_dir / "manifest.split.csv"
        split_path.parent.mkdir(parents=True, exist_ok=True)
        write_manifest(split_path, rows)
        print(f"Created source-group-safe split manifest at {split_path}")
    validate_group_splits(rows)
    _check_classes(rows)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but no CUDA-enabled PyTorch GPU is available.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    use_ela = (args.arch == "v2") and (not args.no_ela)
    in_channels = 6 if use_ela else 3
    train_data = ForensicsDataset.for_split(rows, args.data_root, "train", args.image_size, augment=True, use_ela=use_ela)
    validation_data = ForensicsDataset.for_split(rows, args.data_root, "validation", args.image_size, use_ela=use_ela)
    test_data = ForensicsDataset.for_split(rows, args.data_root, "test", args.image_size, use_ela=use_ela)
    loader_options = {"num_workers": args.workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, **loader_options)
    validation_loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False, **loader_options)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, **loader_options)

    if args.arch == "v2":
        model = MultiTaskForensicsNetV2(in_channels=in_channels).to(device)
        arch_name = "MultiTaskForensicsNet-v2"
        version_prefix = "doctored-image-v2"
    else:
        model = MultiTaskForensicsNet().to(device)
        arch_name = "MultiTaskForensicsNet-v1"
        version_prefix = "doctored-image-v1"
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    weights = _class_weights(rows, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "forgery_model.pt"
    best_score = float("-inf")
    best_epoch = 0
    thresholds = [round(value / 100, 2) for value in range(10, 91, 5)]

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        sample_count = 0
        for images, labels, masks in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                outputs = model(images)
                loss = multitask_loss(outputs, labels, masks, class_weights=weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += float(loss.detach()) * images.shape[0]
            sample_count += images.shape[0]
        scheduler.step()

        validation = evaluate(model, validation_loader, device, thresholds=thresholds)
        mask_threshold = choose_mask_threshold(validation)
        mask_f1 = validation["localization"][mask_threshold]["f1"]
        score = 0.5 * validation["macro_f1"] + 0.5 * mask_f1
        print(
            f"epoch={epoch}/{args.epochs} loss={epoch_loss / max(sample_count, 1):.4f} "
            f"val_macro_f1={validation['macro_f1']:.4f} val_mask_f1={mask_f1:.4f} "
            f"val_mask_iou={validation['localization'][mask_threshold]['iou']:.4f}"
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save(
                {
                    "architecture": arch_name,
                    "class_names": list(CLASS_NAMES),
                    "image_size": args.image_size,
                    "in_channels": in_channels,
                    "use_ela": use_ela,
                    "model_version": f"{version_prefix}-epoch-{epoch}",
                    "state_dict": model.state_dict(),
                },
                checkpoint_path,
            )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    validation = evaluate(model, validation_loader, device, thresholds=thresholds)
    temperature = fit_temperature(validation["logits"], validation["targets"])
    mask_threshold = choose_mask_threshold(validation)
    confidence_thresholds = choose_confidence_thresholds(
        validation["logits"], validation["targets"], temperature, args.minimum_precision
    )
    test_metrics = evaluate(
        model,
        test_loader,
        device,
        thresholds=[mask_threshold],
        temperature=temperature,
    )
    test_metrics["selective"] = selective_metrics(
        test_metrics["logits"], test_metrics["targets"], temperature, confidence_thresholds
    )
    checkpoint.update(
        {
            "temperature": temperature,
            "mask_threshold": float(mask_threshold),
            "confidence_thresholds": confidence_thresholds,
            "minimum_precision_target": args.minimum_precision,
            "best_epoch": best_epoch,
            "validation_macro_f1": validation["macro_f1"],
        }
    )
    torch.save(checkpoint, checkpoint_path)
    summary = {
        "model_version": checkpoint["model_version"],
        "best_epoch": best_epoch,
        "validation_temperature": temperature,
        "validation_mask_threshold": float(mask_threshold),
        "validation_confidence_thresholds": confidence_thresholds,
        "minimum_precision_target": args.minimum_precision,
        "test": _json_metrics(test_metrics),
        "classes": list(CLASS_NAMES),
        "image_size": args.image_size,
        "training_examples": len(train_data),
        "validation_examples": len(validation_data),
        "test_examples": len(test_data),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved checkpoint to {checkpoint_path}")
    print(f"Saved held-out test metrics to {args.output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
