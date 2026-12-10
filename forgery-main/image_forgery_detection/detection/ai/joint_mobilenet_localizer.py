"""MobileNetV2 shared encoder with binary and pixel-localization heads."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


JOINT_CLASS_NAMES = ("genuine", "forged")
JOINT_IMAGE_SIZE = 256
JOINT_MODEL_VERSION = "casia1-comofod-mobilenetv2-compact-unet-v2"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SeparableConvBlock(nn.Sequential):
    """Low-cost pointwise/depthwise decoder block for CPU-friendly training."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1,
                      groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1,
                      groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class MobileNetV2Localizer(nn.Module):
    """Shared MobileNetV2 classifier and U-Net-style decoder."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.features = mobilenet_v2(weights=weights).features
        self.classifier = nn.Linear(1280, len(JOINT_CLASS_NAMES))
        self.decode16 = SeparableConvBlock(1280 + 96, 256)
        self.decode8 = SeparableConvBlock(256 + 32, 128)
        self.decode4 = SeparableConvBlock(128 + 24, 64)
        self.decode2 = SeparableConvBlock(64 + 32, 32)
        self.decode1 = SeparableConvBlock(32 + 3, 24)
        self.mask_head = nn.Conv2d(24, 1, kernel_size=1)

    def forward(self, images):
        skips = {}
        value = images
        for index, layer in enumerate(self.features):
            value = layer(value)
            if index in {0, 3, 6, 13, 18}:
                skips[index] = value

        class_logits = self.classifier(F.adaptive_avg_pool2d(value, 1).flatten(1))
        decoded = self.decode16(torch.cat([
            F.interpolate(value, size=skips[13].shape[-2:], mode="bilinear", align_corners=False),
            skips[13],
        ], dim=1))
        decoded = self.decode8(torch.cat([
            F.interpolate(decoded, size=skips[6].shape[-2:], mode="bilinear", align_corners=False),
            skips[6],
        ], dim=1))
        decoded = self.decode4(torch.cat([
            F.interpolate(decoded, size=skips[3].shape[-2:], mode="bilinear", align_corners=False),
            skips[3],
        ], dim=1))
        decoded = self.decode2(torch.cat([
            F.interpolate(decoded, size=skips[0].shape[-2:], mode="bilinear", align_corners=False),
            skips[0],
        ], dim=1))
        decoded = self.decode1(torch.cat([
            F.interpolate(decoded, size=images.shape[-2:], mode="bilinear", align_corners=False),
            images,
        ], dim=1))
        mask_logits = self.mask_head(decoded)
        return {"class_logits": class_logits, "mask_logits": mask_logits}


def unfreeze_last_blocks(model, count=3):
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for block in list(model.features.children())[-count:]:
        for parameter in block.parameters():
            parameter.requires_grad = True


def trainable_heads(model):
    for module in (model.classifier, model.decode16, model.decode8, model.decode4,
                   model.decode2, model.decode1, model.mask_head):
        for parameter in module.parameters():
            parameter.requires_grad = True


def set_frozen_batchnorm_eval(model):
    for module in model.features.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not any(parameter.requires_grad for parameter in module.parameters()):
                module.eval()


def joint_loss(outputs, class_targets, mask_targets, mask_valid):
    class_loss = F.cross_entropy(outputs["class_logits"], class_targets)
    if not bool(mask_valid.any()):
        return class_loss, class_loss.detach(), torch.zeros_like(class_loss)
    mask_logits = outputs["mask_logits"][mask_valid]
    targets = mask_targets[mask_valid]
    bce = F.binary_cross_entropy_with_logits(mask_logits, targets)
    probabilities = torch.sigmoid(mask_logits)
    axes = (1, 2, 3)
    intersection = (probabilities * targets).sum(dim=axes)
    denominator = probabilities.sum(dim=axes) + targets.sum(dim=axes)
    dice = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
    mask_loss = bce + dice
    return class_loss + mask_loss, class_loss, mask_loss
