"""Train a two-class MobileNetV2 (RGB or RGB+ELA) on a grouped CASIA split."""

import argparse
import json
from collections import Counter
from pathlib import Path
import random
import time

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .casia1_data import Casia1Dataset, read_manifest
from .casia1_metrics import (
    class_weights,
    collect_logits,
    evaluate_loader,
    fit_temperature,
    metrics_from_logits,
    select_decision_threshold,
)
from .mobilenetv2 import (
    CLASS_NAMES,
    DEFAULT_IMAGE_SIZE,
    ELA_MEAN,
    ELA_STD,
    FORENSIC_ARCHITECTURE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LEGACY_ARCHITECTURE,
    MODEL_VERSION,
    build_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_device(choice):
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; refusing to silently use CPU.")
        return torch.device("cuda")
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def _loader(rows, data_root, split, batch_size, workers, image_size, use_ela, sampler_mode="none", seed=2026):
    dataset = Casia1Dataset(
        rows,
        data_root,
        split,
        training=(split == "train"),
        image_size=image_size,
        use_ela=use_ela,
    )
    sampler = None
    if split == "train" and sampler_mode == "weighted":
        counts = Counter(row["label"] for row in dataset.rows)
        sample_weights = [1.0 / counts[row["label"]] for row in dataset.rows]
        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(dataset),
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train" and sampler is None),
        sampler=sampler,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def _train_phase(model, train_loader, validation_loader, optimizer, scheduler, criterion, device,
                 epochs, patience, output_path, metadata, phase):
    previous_best = float("inf")
    if output_path.is_file():
        previous = torch.load(output_path, map_location="cpu", weights_only=True)
        previous_best = float(previous.get("best_validation_loss", float("inf")))
    best_validation_loss = previous_best
    phase_best_loss = float("inf")
    phase_best_state = None
    stale_epochs = 0
    history = []
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        model.train()
        for module in model.features.modules():
            if module is model.features:
                continue
            if not any(parameter.requires_grad for parameter in module.parameters()):
                module.eval()
        running_loss, correct, seen = 0.0, 0, 0
        for images, labels, _ in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach()) * len(labels)
            correct += int(logits.argmax(dim=1).eq(labels).sum())
            seen += len(labels)

        if scheduler is not None:
            scheduler.step()

        validation = evaluate_loader(model, validation_loader, device)
        epoch_record = {
            "phase": phase,
            "epoch": epoch,
            "train_loss": running_loss / max(seen, 1),
            "train_accuracy": correct / max(seen, 1),
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"],
            "validation_macro_f1": validation["macro_f1"],
            "seconds": round(time.monotonic() - started, 1),
        }
        history.append(epoch_record)
        print(json.dumps(epoch_record), flush=True)

        state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if validation["loss"] < phase_best_loss:
            phase_best_loss = validation["loss"]
            phase_best_state = state
            stale_epochs = 0
        else:
            stale_epochs += 1

        if validation["loss"] < best_validation_loss:
            best_validation_loss = validation["loss"]
            torch.save({
                **metadata,
                "state_dict": state,
                "best_validation_loss": best_validation_loss,
                "selected_phase": phase,
                "selected_epoch": epoch,
            }, output_path)
        if stale_epochs >= patience:
            print(f"Early stopping {phase} after {epoch} epoch(s).", flush=True)
            break
    if phase_best_state is None:
        raise RuntimeError(f"No valid checkpoint was produced during {phase}.")
    model.load_state_dict(phase_best_state)
    return best_validation_loss, history


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.threads)
    device = _resolve_device(args.device)

    rows = read_manifest(args.manifest)
    data_root = Path(args.data_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite anything: {output_dir}. "
            "Choose a new --output-dir."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    use_ela = not args.no_ela
    in_channels = 6 if use_ela else 3
    architecture = FORENSIC_ARCHITECTURE if (use_ela or args.image_size != 224) else LEGACY_ARCHITECTURE

    weights = class_weights(rows, "train").to(device) if args.loss_mode == "weighted" else None
    train_loader = _loader(
        rows, data_root, "train", args.batch_size, args.workers, args.image_size, use_ela, args.sampler, args.seed
    )
    validation_loader = _loader(
        rows, data_root, "validation", args.batch_size, args.workers, args.image_size, use_ela
    )

    model = build_model(pretrained=not args.no_pretrained, in_channels=in_channels).to(device)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    criterion = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    output_path = output_dir / "best_model.pt"
    metadata = {
        "architecture": architecture,
        "model_version": MODEL_VERSION,
        "class_names": list(CLASS_NAMES),
        "image_size": args.image_size,
        "in_channels": in_channels,
        "use_ela": use_ela,
        "normalization": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "ela_mean": list(ELA_MEAN) if use_ela else None,
            "ela_std": list(ELA_STD) if use_ela else None,
        },
        "preprocessing": (
            f"EXIF transpose; {'RGB+ELA (JPEG q90) ' if use_ela else 'RGB '}aspect-preserving "
            f"bilinear resize and center pad to {args.image_size}x{args.image_size}; normalized."
        ),
        "augmentation": ["lossless random horizontal/vertical flip", "lossless 90/180/270-degree rotation"],
        "dataset": "Grouped CASIA manifest",
        "training_seed": args.seed,
        "device": str(device),
        "pretrained_weights": "MobileNet_V2_Weights.DEFAULT" if not args.no_pretrained else "not used by explicit option",
        "loss_mode": args.loss_mode,
        "label_smoothing": args.label_smoothing,
        "class_weights": weights.detach().cpu().tolist() if weights is not None else None,
        "sampler": args.sampler,
        "batch_size": args.batch_size,
        "head_epochs": args.head_epochs,
        "finetune_epochs": args.finetune_epochs,
        "unfreeze_blocks": args.unfreeze_blocks,
        "patience": args.patience,
        "head_learning_rate": args.head_lr,
        "finetune_learning_rate": args.finetune_lr,
        "temperature": 1.0,
        "decision_threshold": 0.5,
        "test_split_accessed": False,
    }
    (output_dir / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    history = []
    if args.head_epochs:
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.head_lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.head_epochs)
        _, phase_history = _train_phase(
            model, train_loader, validation_loader, optimizer, scheduler, criterion, device,
            args.head_epochs, args.patience, output_path, metadata, "frozen_backbone",
        )
        history.extend(phase_history)

    if args.finetune_epochs:
        feature_blocks = list(model.features.children())
        if args.unfreeze_blocks < 0 or args.unfreeze_blocks >= len(feature_blocks):
            unfrozen = feature_blocks
        else:
            unfrozen = feature_blocks[-args.unfreeze_blocks:]
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        for block in unfrozen:
            for parameter in block.parameters():
                parameter.requires_grad = True

        # Differential LR: slower for early texture/stem layers, faster for top blocks & classifier.
        early_params = [p for block in unfrozen[:-4] for p in block.parameters() if p.requires_grad]
        late_params = [p for block in unfrozen[-4:] for p in block.parameters() if p.requires_grad]
        param_groups = [{"params": model.classifier.parameters(), "lr": args.finetune_lr}]
        if late_params:
            param_groups.append({"params": late_params, "lr": args.finetune_lr * 0.5})
        if early_params:
            param_groups.append({"params": early_params, "lr": args.finetune_lr * 0.2})

        optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.finetune_epochs)
        _, phase_history = _train_phase(
            model, train_loader, validation_loader, optimizer, scheduler, criterion, device,
            args.finetune_epochs, args.patience, output_path, metadata, "backbone_finetune",
        )
        history.extend(phase_history)

    checkpoint = torch.load(output_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)

    # Calibrate temperature and classification threshold on validation split only.
    val_logits, val_labels, val_subgroups = collect_logits(model, validation_loader, device)
    temperature = fit_temperature(val_logits, val_labels)
    scaled_scores = torch.softmax(val_logits / temperature, dim=1)[:, 1].tolist()
    decision_threshold = select_decision_threshold(scaled_scores, val_labels.tolist())

    checkpoint["temperature"] = temperature
    checkpoint["decision_threshold"] = decision_threshold
    metadata["temperature"] = temperature
    metadata["decision_threshold"] = decision_threshold
    torch.save(checkpoint, output_path)

    validation_metrics = metrics_from_logits(
        val_logits,
        val_labels,
        val_subgroups,
        temperature=temperature,
        decision_threshold=decision_threshold,
    )
    validation_metrics.update({
        "model_version": MODEL_VERSION,
        "selected_phase": checkpoint["selected_phase"],
        "selected_epoch": checkpoint["selected_epoch"],
        "selection_metric": "minimum validation cross-entropy loss",
        "split": "validation",
        "test_split_accessed": False,
    })
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (output_dir / "validation_metrics.json").write_text(
        json.dumps(validation_metrics, indent=2), encoding="utf-8"
    )
    (output_dir / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({
        "checkpoint": str(output_path),
        "validation_metrics": validation_metrics,
        "test_split_accessed": False,
    }, indent=2), flush=True)
    return validation_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "training_data" / "casia1" / "manifest.csv")
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\downloads\CASIA 1.0 dataset"))
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "trained_models" / "casia1-mobilenetv2")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--no-ela", action="store_true", help="Disable JPEG ELA channels and train RGB-only.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--head-epochs", type=int, default=6)
    parser.add_argument("--finetune-epochs", type=int, default=20)
    parser.add_argument("--unfreeze-blocks", type=int, default=-1, help="-1 unfreezes all feature blocks during fine-tuning.")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=2e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--loss-mode", choices=("weighted", "unweighted"), default="weighted")
    parser.add_argument("--sampler", choices=("none", "weighted"), default="none")
    parser.add_argument("--no-pretrained", action="store_true", help="Use only for a deliberate non-transfer-learning experiment.")
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.patience) < 1 or min(args.head_epochs, args.finetune_epochs) < 0:
        parser.error("batch-size, threads and patience must be positive; epochs cannot be negative")
    if args.image_size < 128 or args.image_size > 1024:
        parser.error("image-size must be between 128 and 1024")
    if args.head_epochs + args.finetune_epochs < 1:
        parser.error("At least one training epoch must be enabled.")
    if args.loss_mode == "weighted" and args.sampler == "weighted":
        parser.error("Do not combine weighted loss with WeightedRandomSampler.")
    train(args)


if __name__ == "__main__":
    main()
