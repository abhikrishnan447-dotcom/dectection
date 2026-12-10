"""Run binary CASIA MobileNetV2 (v1 or v2) inference on one image."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from .mobilenetv2 import (
    CLASS_NAMES,
    FORENSIC_ARCHITECTURE,
    IMAGE_SIZE,
    LEGACY_ARCHITECTURE,
    MODEL_VERSION,
    build_model,
    image_tensor,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_device(device_name):
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; refusing to silently use CPU.")
        return torch.device("cuda")
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def predict(image_path, checkpoint_path, device_name="auto"):
    device = _resolve_device(device_name)
    image_path, checkpoint_path = Path(image_path), Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("architecture") not in {LEGACY_ARCHITECTURE, FORENSIC_ARCHITECTURE}:
        raise ValueError("Unsupported CASIA MobileNetV2 checkpoint architecture.")
    if checkpoint.get("class_names") != list(CLASS_NAMES):
        raise ValueError("Checkpoint classes do not match this predictor.")

    image_size = int(checkpoint.get("image_size", IMAGE_SIZE))
    in_channels = int(checkpoint.get("in_channels", 3))
    use_ela = bool(checkpoint.get("use_ela", in_channels == 6))
    temperature = float(checkpoint.get("temperature", 1.0))
    decision_threshold = float(checkpoint.get("decision_threshold", 0.5))

    model = build_model(pretrained=False, in_channels=in_channels).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    with Image.open(image_path) as opened:
        opened.load()
        tensor = image_tensor(opened, image_size=image_size, use_ela=use_ela).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor)[0] / max(temperature, 1e-4), dim=0)
        forged_prob = float(probabilities[1])
        predicted_index = 1 if forged_prob >= decision_threshold else 0
        confidence = float(probabilities[predicted_index])
    result = {
        "prediction": CLASS_NAMES[predicted_index],
        "confidence_score": confidence * 100.0,
        "forged_probability": forged_prob * 100.0,
        "decision_threshold": decision_threshold,
        "temperature": temperature,
        "score_type": "temperature-scaled softmax score" if temperature != 1.0 else "raw softmax top-class score; not calibrated and not a guarantee",
        "model_version": checkpoint.get("model_version", MODEL_VERSION),
        "forgery_type": None,
        "localization": None,
        "localization_note": "Not trained: CASIA 1.0 Gt masks were unavailable.",
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "trained_models" / "casia1-mobilenetv2" / "best_model.pt")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    print(json.dumps(predict(args.image, args.checkpoint, args.device), indent=2))


if __name__ == "__main__":
    main()
