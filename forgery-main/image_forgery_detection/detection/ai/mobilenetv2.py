"""Shared MobileNetV2 architecture and forensic preprocessing for binary classification."""

from PIL import Image, ImageOps

from .forensics import compute_ela_image, letterbox_rgb, lossless_augment


CLASS_NAMES = ("genuine", "forged")
LEGACY_ARCHITECTURE = "torchvision-mobilenet_v2-casia1-binary-v1"
FORENSIC_ARCHITECTURE = "torchvision-mobilenet_v2-casia1-binary-v2"
LEGACY_MODEL_VERSION = "casia1-mobilenetv2-v1"
MODEL_VERSION = "casia1-mobilenetv2-v2"
IMAGE_SIZE = 224
DEFAULT_IMAGE_SIZE = 384
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ELA_MEAN = (0.5, 0.5, 0.5)
ELA_STD = (0.25, 0.25, 0.25)


def letterbox_image(image, size=IMAGE_SIZE):
    """Resize without changing aspect ratio, then center-pad to a square."""
    return letterbox_rgb(image, size)


def build_transform(training=False, size=IMAGE_SIZE):
    """ImageNet-normalized RGB preprocessing; augmentation is lossless and train-only."""
    from torchvision import transforms

    operations = [transforms.Lambda(lambda image: letterbox_rgb(image, size))]
    if training:
        operations.append(transforms.Lambda(lambda image: lossless_augment(image)))
    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return transforms.Compose(operations)


def prepare_sample_tensor(image, image_size=DEFAULT_IMAGE_SIZE, use_ela=True, training=False):
    """Build a normalized 3-channel (RGB) or 6-channel (RGB+ELA) CHW tensor."""
    from torchvision import transforms

    rgb = ImageOps.exif_transpose(image).convert("RGB")
    if use_ela:
        ela = compute_ela_image(rgb)
        if training:
            rgb, ela = lossless_augment(rgb, ela)
        rgb_canvas = letterbox_rgb(rgb, image_size)
        ela_canvas = letterbox_rgb(ela, image_size, fill=(0, 0, 0))
        rgb_tensor = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(transforms.ToTensor()(rgb_canvas))
        ela_tensor = transforms.Normalize(ELA_MEAN, ELA_STD)(transforms.ToTensor()(ela_canvas))
        import torch

        return torch.cat((rgb_tensor, ela_tensor), dim=0)

    if training:
        rgb = lossless_augment(rgb)
    rgb_canvas = letterbox_rgb(rgb, image_size)
    return transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(transforms.ToTensor()(rgb_canvas))


def build_model(pretrained=False, in_channels=3):
    """Build a two-class torchvision MobileNetV2 model with optional RGB+ELA stem."""
    from torch import nn
    import torch
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    if in_channels not in {3, 6}:
        raise ValueError(f"Unsupported MobileNetV2 input channels: {in_channels}")
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    if in_channels == 6:
        first_conv = model.features[0][0]
        expanded = nn.Conv2d(
            6,
            first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            bias=first_conv.bias is not None,
        )
        if pretrained:
            with torch.no_grad():
                expanded.weight[:, :3].copy_(first_conv.weight)
                expanded.weight[:, 3:6].copy_(first_conv.weight * 0.5)
        model.features[0][0] = expanded
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(CLASS_NAMES))
    return model


def image_tensor(image, image_size=IMAGE_SIZE, use_ela=False):
    """Return a normalized 1xCxHxW tensor for inference."""
    return prepare_sample_tensor(
        image,
        image_size=image_size,
        use_ela=use_ela,
        training=False,
    ).unsqueeze(0)
