"""Re-evaluate a saved CASIA MobileNetV2 (v1 or v2) checkpoint on the held-out test split."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .casia1_data import Casia1Dataset, read_manifest
from .casia1_metrics import evaluate_loader
from .mobilenetv2 import (
    CLASS_NAMES,
    FORENSIC_ARCHITECTURE,
    IMAGE_SIZE,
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


def evaluate(args):
    device = _resolve_device(args.device)
    rows = read_manifest(args.manifest)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint.get("architecture") not in {LEGACY_ARCHITECTURE, FORENSIC_ARCHITECTURE}:
        raise ValueError("Unsupported CASIA MobileNetV2 checkpoint architecture.")
    if checkpoint.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Checkpoint binary classes do not match this project.")

    image_size = int(checkpoint.get("image_size", IMAGE_SIZE))
    in_channels = int(checkpoint.get("in_channels", 3))
    use_ela = bool(checkpoint.get("use_ela", in_channels == 6))
    temperature = float(checkpoint.get("temperature", 1.0))
    decision_threshold = float(checkpoint.get("decision_threshold", 0.5))

    model = build_model(pretrained=False, in_channels=in_channels).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    test_data = Casia1Dataset(
        rows,
        args.data_root,
        "test",
        training=False,
        image_size=image_size,
        use_ela=use_ela,
    )
    loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    metrics = evaluate_loader(
        model,
        loader,
        device,
        temperature=temperature,
        decision_threshold=decision_threshold,
    )
    metrics.update({
        "model_version": checkpoint.get("model_version", MODEL_VERSION),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "image_size": image_size,
        "use_ela": use_ela,
        "test_used_for_training_or_selection": False,
    })
    output = Path(args.output) if args.output else Path(args.checkpoint).with_name("metrics.json")
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"metrics_file": str(output.resolve()), "metrics": metrics}, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "training_data" / "casia1" / "manifest.csv")
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\downloads\CASIA 1.0 dataset"))
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "trained_models" / "casia1-mobilenetv2" / "best_model.pt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
