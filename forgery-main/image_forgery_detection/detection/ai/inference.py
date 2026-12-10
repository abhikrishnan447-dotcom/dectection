"""Optional Django inference adapter for a trained local checkpoint.

PyTorch is imported only when a checkpoint is configured, so the website remains
usable while the training environment and weights are still being prepared.
"""

from io import BytesIO
import logging
from pathlib import Path
import threading

from PIL import Image, ImageOps

from django.conf import settings
from django.core.files.base import ContentFile

from ..models import ImageAnalysis
from .forensics import compute_ela_image, letterbox_geometry


CLASS_NAMES = ("original", "copy_move", "splicing")


logger = logging.getLogger(__name__)
_MODEL_CACHE = None
_CASIA_MODEL_CACHE = None
_JOINT_MODEL_CACHE = None
_MODEL_LOCK = threading.Lock()


def _checkpoint_path():
    path = Path(settings.FORGERY_MODEL_PATH)
    return path if path.is_absolute() else settings.BASE_DIR / path


def _casia_checkpoint_path():
    path = Path(settings.CASIA_MOBILENETV2_MODEL_PATH)
    return path if path.is_absolute() else settings.BASE_DIR / path


def _joint_checkpoint_path():
    configured = getattr(settings, "JOINT_FORGERY_MODEL_PATH", "")
    if not configured:
        return None
    path = Path(configured)
    return path if path.is_absolute() else settings.BASE_DIR / path


def _resolve_device(torch):
    configured_device = settings.FORGERY_MODEL_DEVICE
    if configured_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA inference was requested but is unavailable.")
    return torch.device(
        "cuda" if configured_device == "cuda" or (configured_device == "auto" and torch.cuda.is_available()) else "cpu"
    )


def _load_casia_model():
    """Load the binary CASIA MobileNetV2 checkpoint (v1 or v2) only when present."""
    global _CASIA_MODEL_CACHE
    path = _casia_checkpoint_path()
    if not path.is_file():
        return None
    signature = (str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size)
    with _MODEL_LOCK:
        if _CASIA_MODEL_CACHE and _CASIA_MODEL_CACHE[0] == signature:
            return _CASIA_MODEL_CACHE[1:]

        import torch
        from .mobilenetv2 import (
            CLASS_NAMES as CASIA_CLASS_NAMES,
            FORENSIC_ARCHITECTURE,
            IMAGE_SIZE,
            IMAGENET_MEAN,
            IMAGENET_STD,
            LEGACY_ARCHITECTURE,
            MODEL_VERSION,
            build_model,
        )

        device = _resolve_device(torch)
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        architecture = checkpoint.get("architecture")
        if architecture not in {LEGACY_ARCHITECTURE, FORENSIC_ARCHITECTURE}:
            raise ValueError("Unsupported CASIA MobileNetV2 checkpoint architecture.")
        if checkpoint.get("class_names") != list(CASIA_CLASS_NAMES):
            raise ValueError("CASIA checkpoint classes do not match this application.")

        image_size = int(checkpoint.get("image_size", IMAGE_SIZE))
        if architecture == LEGACY_ARCHITECTURE and image_size != 224:
            raise ValueError("CASIA v1 checkpoint preprocessing size is invalid.")
        if image_size < 128 or image_size > 1024:
            raise ValueError("CASIA checkpoint preprocessing size is invalid.")

        in_channels = int(checkpoint.get("in_channels", 3))
        use_ela = bool(checkpoint.get("use_ela", in_channels == 6))
        normalization = checkpoint.get("normalization", {})
        if normalization.get("mean") != list(IMAGENET_MEAN) or normalization.get("std") != list(IMAGENET_STD):
            raise ValueError("CASIA checkpoint preprocessing metadata is unsupported.")

        temperature = float(checkpoint.get("temperature", 1.0))
        decision_threshold = float(checkpoint.get("decision_threshold", 0.5))
        if temperature <= 0 or not 0 <= decision_threshold <= 1:
            raise ValueError("CASIA checkpoint calibration metadata is invalid.")

        model = build_model(pretrained=False, in_channels=in_channels)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.to(device)
        model.eval()
        version = str(checkpoint.get("model_version", MODEL_VERSION))[:80]
        _CASIA_MODEL_CACHE = (
            signature, model, torch, device, version, image_size, use_ela, temperature, decision_threshold
        )
        return _CASIA_MODEL_CACHE[1:]


def _load_joint_model():
    """Load the opt-in CASIA + CoMoFoD classifier/localizer checkpoint."""
    global _JOINT_MODEL_CACHE
    path = _joint_checkpoint_path()
    if path is None or not path.is_file():
        return None
    signature = (str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size)
    with _MODEL_LOCK:
        if _JOINT_MODEL_CACHE and _JOINT_MODEL_CACHE[0] == signature:
            return _JOINT_MODEL_CACHE[1:]

        import torch
        from .joint_mobilenet_localizer import (
            IMAGENET_MEAN,
            IMAGENET_STD,
            JOINT_CLASS_NAMES,
            JOINT_MODEL_VERSION,
            MobileNetV2Localizer,
        )

        device = _resolve_device(torch)
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if checkpoint.get("architecture") != "torchvision-mobilenet_v2-compact-depthwise-unet-v2":
            raise ValueError("Unsupported joint MobileNetV2 checkpoint architecture.")
        if checkpoint.get("classes") != list(JOINT_CLASS_NAMES):
            raise ValueError("Joint checkpoint classes do not match this application.")
        image_size = int(checkpoint.get("input_size", 0))
        if image_size < 128 or image_size > 1024:
            raise ValueError("Joint checkpoint preprocessing size is invalid.")
        normalization = checkpoint.get("normalization", {})
        if normalization.get("mean") != list(IMAGENET_MEAN) or normalization.get("std") != list(IMAGENET_STD):
            raise ValueError("Joint checkpoint preprocessing metadata is unsupported.")
        model = MobileNetV2Localizer(pretrained=False)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.to(device)
        model.eval()
        version = str(checkpoint.get("model_version", JOINT_MODEL_VERSION))[:80]
        _JOINT_MODEL_CACHE = (signature, model, torch, device, image_size, version)
        return _JOINT_MODEL_CACHE[1:]


def _load_model():
    global _MODEL_CACHE
    path = _checkpoint_path()
    if not path.is_file():
        return None
    signature = (str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size)
    with _MODEL_LOCK:
        if _MODEL_CACHE and _MODEL_CACHE[0] == signature:
            return _MODEL_CACHE[1:]

        import torch
        from .network import MultiTaskForensicsNet, MultiTaskForensicsNetV2

        device = _resolve_device(torch)
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        architecture = checkpoint.get("architecture")
        if architecture not in {"MultiTaskForensicsNet-v1", "MultiTaskForensicsNet-v2"}:
            raise ValueError("Unsupported model architecture.")
        if checkpoint.get("class_names") != list(CLASS_NAMES):
            raise ValueError("Checkpoint classes do not match this application.")
        image_size = int(checkpoint.get("image_size", 0))
        if image_size < 128 or image_size > 2048:
            raise ValueError("Checkpoint image size is invalid.")
        temperature = float(checkpoint.get("temperature", 1.0))
        mask_threshold = float(checkpoint.get("mask_threshold", 1.01))
        if temperature <= 0 or not 0 <= mask_threshold <= 1:
            raise ValueError("Checkpoint calibration metadata is invalid.")
        thresholds = checkpoint.get("confidence_thresholds", {})
        if any(name not in thresholds for name in CLASS_NAMES):
            raise ValueError("Checkpoint is missing calibrated class thresholds.")

        in_channels = int(checkpoint.get("in_channels", 3))
        use_ela = bool(checkpoint.get("use_ela", in_channels == 6))
        if architecture == "MultiTaskForensicsNet-v2":
            model = MultiTaskForensicsNetV2(in_channels=in_channels)
        else:
            model = MultiTaskForensicsNet()
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.to(device)
        model.eval()
        _MODEL_CACHE = (
            signature,
            model,
            torch,
            device,
            image_size,
            temperature,
            float(mask_threshold),
            thresholds,
            str(checkpoint.get("model_version", "trained-model")),
            use_ela,
        )
        return _MODEL_CACHE[1:]


def _letterbox_canvas(image, size, fill=(127, 127, 127)):
    width, height = image.size
    resized_width, resized_height, left, top = letterbox_geometry(width, height, size)
    resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, (left, top))
    return canvas


def _heatmap_png(image, mask_probabilities, image_size, threshold):
    import numpy as np

    width, height = image.size
    resized_width, resized_height, left, top = letterbox_geometry(width, height, image_size)
    probabilities = Image.fromarray(
        np.clip(mask_probabilities * 255, 0, 255).astype(np.uint8), mode="L"
    )
    probabilities = probabilities.crop((left, top, left + resized_width, top + resized_height))
    probabilities = probabilities.resize((width, height), Image.Resampling.BILINEAR)
    values = np.asarray(probabilities, dtype=np.float32) / 255.0
    selected = values >= threshold
    if not selected.any():
        return None

    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    alpha = np.where(selected, 0.22 + 0.5 * np.clip((values - threshold) / max(1 - threshold, 1e-6), 0, 1), 0)
    forensic_color = np.zeros_like(base)
    forensic_color[..., 0] = 255
    forensic_color[..., 1] = 56
    forensic_color[..., 2] = 48
    composite = np.clip(base * (1 - alpha[..., None]) + forensic_color * alpha[..., None], 0, 255)
    output = BytesIO()
    Image.fromarray(composite.astype(np.uint8), mode="RGB").save(output, format="PNG")
    return output.getvalue()


def _mark_unavailable(analysis):
    analysis.status = ImageAnalysis.Status.INCONCLUSIVE
    analysis.model_available = False
    analysis.forgery_type = ""
    analysis.confidence_score = None
    analysis.model_version = ""
    analysis.heatmap = ""
    analysis.save(update_fields=[
        "status", "model_available", "forgery_type", "confidence_score", "model_version", "heatmap"
    ])
    return analysis


def _run_casia_analysis(analysis, loaded):
    """Run binary-only inference. CASIA 1.0 here has no pixel masks/localizer."""
    if loaded is None:
        return _mark_unavailable(analysis)
    model, torch, device, model_version, image_size, use_ela, temperature, decision_threshold = loaded
    try:
        from .mobilenetv2 import CLASS_NAMES as CASIA_CLASS_NAMES, image_tensor

        with analysis.image.open("rb") as source:
            with Image.open(source) as opened:
                opened.load()
                tensor = image_tensor(opened, image_size=image_size, use_ela=use_ela).to(device)
        with torch.inference_mode():
            probabilities = torch.softmax(model(tensor)[0] / max(temperature, 1e-4), dim=0)
            forged_prob = float(probabilities[1])
            predicted_index = 1 if forged_prob >= decision_threshold else 0
            confidence = float(probabilities[predicted_index])
        prediction = CASIA_CLASS_NAMES[predicted_index]
        analysis.model_available = True
        analysis.model_version = model_version
        analysis.confidence_score = confidence * 100.0
        analysis.forgery_type = ""
        analysis.heatmap = ""
        analysis.status = (
            ImageAnalysis.Status.ORIGINAL if prediction == "genuine" else ImageAnalysis.Status.FORGED
        )
        analysis.save(update_fields=[
            "status", "model_available", "forgery_type", "confidence_score", "model_version", "heatmap"
        ])
        return analysis
    except Exception:
        logger.error("CASIA inference failed for analysis %s; returning an inconclusive result.", analysis.pk)
        return _mark_unavailable(analysis)


def _run_joint_analysis(analysis, loaded):
    """Use the opt-in binary/localization model without changing its default thresholds."""
    if loaded is None:
        return _mark_unavailable(analysis)
    model, torch, device, image_size, model_version = loaded
    try:
        import numpy as np
        from .joint_mobilenet_localizer import IMAGENET_MEAN, IMAGENET_STD

        with analysis.image.open("rb") as source:
            with Image.open(source) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
        canvas = _letterbox_canvas(image, image_size)
        input_array = np.asarray(canvas, dtype=np.float32) / 255.0
        input_tensor = torch.from_numpy(input_array.transpose(2, 0, 1).copy()).unsqueeze(0)
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        input_tensor = ((input_tensor - mean) / std).to(device)

        with torch.inference_mode():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs["class_logits"], dim=1)[0]
            confidence, predicted_index = probabilities.max(dim=0)
            mask_probabilities = torch.sigmoid(outputs["mask_logits"])[0, 0].cpu().numpy()

        prediction = int(predicted_index)
        analysis.model_available = True
        analysis.model_version = model_version
        analysis.confidence_score = float(confidence) * 100.0
        analysis.forgery_type = ""
        analysis.heatmap = ""
        if prediction == 0:
            analysis.status = ImageAnalysis.Status.ORIGINAL
        else:
            analysis.status = ImageAnalysis.Status.FORGED
            heatmap = _heatmap_png(image, mask_probabilities, image_size, threshold=0.5)
            if heatmap is not None:
                analysis.heatmap.save("localization.png", ContentFile(heatmap), save=False)
        analysis.save(update_fields=[
            "status", "model_available", "forgery_type", "confidence_score", "model_version", "heatmap"
        ])
        return analysis
    except Exception:
        logger.error("Joint inference failed for analysis %s; returning an inconclusive result.", analysis.pk)
        return _mark_unavailable(analysis)


def run_analysis(analysis):
    """Run inference when safe weights exist; otherwise preserve an honest result."""
    try:
        joint_path = _joint_checkpoint_path()
        if joint_path is not None:
            return _run_joint_analysis(analysis, _load_joint_model())
        casia_path = _casia_checkpoint_path()
        if casia_path.is_file():
            loaded_casia = _load_casia_model()
            return _run_casia_analysis(analysis, loaded_casia)
        loaded = _load_model()
    except ImportError:
        logger.info("PyTorch is not installed; analysis %s remains inconclusive.", analysis.pk)
        return _mark_unavailable(analysis)
    except Exception:
        logger.error("The configured forgery model could not be loaded for analysis %s.", analysis.pk)
        return _mark_unavailable(analysis)
    if loaded is None:
        return _mark_unavailable(analysis)

    model, torch, device, image_size, temperature, mask_threshold, confidence_thresholds, model_version, use_ela = loaded
    try:
        import numpy as np

        with analysis.image.open("rb") as source:
            with Image.open(source) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
        canvas = _letterbox_canvas(image, image_size)
        rgb = np.asarray(canvas, dtype=np.float32) / 255.0
        if use_ela:
            ela_canvas = _letterbox_canvas(compute_ela_image(image), image_size, fill=(0, 0, 0))
            ela = np.asarray(ela_canvas, dtype=np.float32) / 255.0
            combined = np.concatenate((rgb, ela), axis=2)
        else:
            combined = rgb
        input_tensor = torch.from_numpy(combined.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        with torch.inference_mode():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs["class_logits"] / temperature, dim=1)[0]
            confidence, predicted_index = probabilities.max(dim=0)
            mask_probabilities = torch.sigmoid(outputs["mask_logits"])[0, 0].cpu().numpy()

        predicted_name = CLASS_NAMES[int(predicted_index)]
        confidence_value = float(confidence) * 100
        accepted = float(confidence) >= float(confidence_thresholds[predicted_name])
        analysis.model_available = True
        analysis.model_version = model_version[:80]
        analysis.confidence_score = confidence_value
        analysis.forgery_type = ""
        analysis.heatmap = ""
        if not accepted:
            analysis.status = ImageAnalysis.Status.INCONCLUSIVE
        elif predicted_name == "original":
            analysis.status = ImageAnalysis.Status.ORIGINAL
        else:
            analysis.status = ImageAnalysis.Status.FORGED
            analysis.forgery_type = predicted_name
            heatmap = _heatmap_png(image, mask_probabilities, image_size, mask_threshold)
            if heatmap is not None:
                analysis.heatmap.save("localization.png", ContentFile(heatmap), save=False)

        analysis.save(update_fields=[
            "status", "model_available", "forgery_type", "confidence_score", "model_version", "heatmap"
        ])
        return analysis
    except Exception:
        logger.error("Inference failed for analysis %s; returning an inconclusive result.", analysis.pk)
        return _mark_unavailable(analysis)
