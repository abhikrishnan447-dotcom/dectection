"""Multi-task RGB and forensic-residual networks for image tampering."""

import torch
from torch import nn
from torch.nn import functional as F


NUM_CLASSES = 3
CLASS_NAMES = ("original", "copy_move", "splicing")


def _groups(channels):
    return min(8, channels)


def _srm_kernels():
    """Return 3 classic SRM-style high-pass forensic residual filters (3x1x5x5)."""
    kernels = torch.zeros((3, 1, 5, 5), dtype=torch.float32)
    # 1. Second-order horizontal/vertical residual
    kernels[0, 0, 2, 1:4] = torch.tensor([1.0, -2.0, 1.0]) / 4.0
    # 2. 3x3 edge residual
    kernels[1, 0, 1:4, 1:4] = torch.tensor([
        [-1.0, 2.0, -1.0],
        [2.0, -4.0, 2.0],
        [-1.0, 2.0, -1.0],
    ]) / 4.0
    # 3. 5x5 square high-pass residual
    kernels[2, 0] = torch.tensor([
        [-1.0, 2.0, -2.0, 2.0, -1.0],
        [2.0, -6.0, 8.0, -6.0, 2.0],
        [-2.0, 8.0, -12.0, 8.0, -2.0],
        [2.0, -6.0, 8.0, -6.0, 2.0],
        [-1.0, 2.0, -2.0, 2.0, -1.0],
    ]) / 12.0
    return kernels


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, inputs):
        return self.layers(inputs)


class ChannelAttention(nn.Module):
    """Lightweight Squeeze-and-Excitation block to weight RGB vs forensic cues."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, inputs):
        return inputs * self.gate(inputs)


class ResidualBlock(nn.Module):
    def __init__(self, channels, use_attention=False):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(channels), channels),
        )
        self.attention = ChannelAttention(channels) if use_attention else nn.Identity()
        self.activation = nn.GELU()

    def forward(self, inputs):
        return self.activation(inputs + self.attention(self.block(inputs)))


class MultiTaskForensicsNet(nn.Module):
    """Predict image authenticity/type and a pixel-level tamper mask.

    The input is RGB in [0, 1]. A fixed high-pass residual view is concatenated
    with RGB so the shared encoder can learn both semantic and editing cues.
    """

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.stem = ConvBlock(6, 32)
        self.enc1 = ResidualBlock(32)
        self.down2 = ConvBlock(32, 64, stride=2)
        self.enc2 = ResidualBlock(64)
        self.down3 = ConvBlock(64, 128, stride=2)
        self.enc3 = ResidualBlock(128)
        self.down4 = ConvBlock(128, 256, stride=2)
        self.enc4 = ResidualBlock(256)

        self.dec3 = ConvBlock(256 + 128, 128)
        self.dec2 = ConvBlock(128 + 64, 64)
        self.dec1 = ConvBlock(64 + 32, 32)
        self.mask_head = nn.Conv2d(32, 1, kernel_size=1)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("Expected an NCHW RGB tensor with 3 channels.")
        low_frequency = F.avg_pool2d(rgb, kernel_size=5, stride=1, padding=2)
        forensic_view = rgb - low_frequency
        shared = torch.cat((rgb, forensic_view), dim=1)

        skip1 = self.enc1(self.stem(shared))
        skip2 = self.enc2(self.down2(skip1))
        skip3 = self.enc3(self.down3(skip2))
        deepest = self.enc4(self.down4(skip3))

        decoded = F.interpolate(deepest, size=skip3.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.dec3(torch.cat((decoded, skip3), dim=1))
        decoded = F.interpolate(decoded, size=skip2.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.dec2(torch.cat((decoded, skip2), dim=1))
        decoded = F.interpolate(decoded, size=skip1.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.dec1(torch.cat((decoded, skip1), dim=1))

        mask_logits = self.mask_head(decoded)
        class_logits = self.classifier(deepest)
        return {"class_logits": class_logits, "mask_logits": mask_logits}


class MultiTaskForensicsNetV2(nn.Module):
    """Upgraded multi-task network combining RGB, optional ELA, and SRM noise residuals."""

    def __init__(self, num_classes=NUM_CLASSES, in_channels=6):
        super().__init__()
        if in_channels not in {3, 6}:
            raise ValueError(f"Expected 3 (RGB) or 6 (RGB+ELA) input channels, got {in_channels}.")
        self.in_channels = in_channels
        self.register_buffer("srm_kernels", _srm_kernels())
        # Input: RGB(+ELA) + 3-channel high-pass residual + 3 SRM luminance noise channels
        stem_channels = in_channels + 6

        self.stem = ConvBlock(stem_channels, 48)
        self.enc1 = ResidualBlock(48, use_attention=True)
        self.down2 = ConvBlock(48, 96, stride=2)
        self.enc2 = ResidualBlock(96, use_attention=True)
        self.down3 = ConvBlock(96, 192, stride=2)
        self.enc3 = ResidualBlock(192, use_attention=True)
        self.down4 = ConvBlock(192, 320, stride=2)
        self.enc4 = ResidualBlock(320, use_attention=True)

        self.dec3 = ConvBlock(320 + 192, 192)
        self.dec2 = ConvBlock(192 + 96, 96)
        self.dec1 = ConvBlock(96 + 48, 48)
        self.mask_head = nn.Sequential(
            nn.Conv2d(48, 24, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_groups(24), 24),
            nn.GELU(),
            nn.Conv2d(24, 1, kernel_size=1),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(320, num_classes),
        )

    def forward(self, inputs):
        if inputs.ndim != 4 or inputs.shape[1] != self.in_channels:
            raise ValueError(f"Expected an NCHW tensor with {self.in_channels} channels.")
        rgb = inputs[:, :3]
        low_frequency = F.avg_pool2d(rgb, kernel_size=5, stride=1, padding=2)
        forensic_view = rgb - low_frequency
        luminance = (0.299 * rgb[:, 0:1]) + (0.587 * rgb[:, 1:2]) + (0.114 * rgb[:, 2:3])
        srm_residuals = torch.clamp(F.conv2d(luminance, self.srm_kernels, padding=2), -1.0, 1.0)
        shared = torch.cat((inputs, forensic_view, srm_residuals), dim=1)

        skip1 = self.enc1(self.stem(shared))
        skip2 = self.enc2(self.down2(skip1))
        skip3 = self.enc3(self.down3(skip2))
        deepest = self.enc4(self.down4(skip3))

        decoded = F.interpolate(deepest, size=skip3.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.dec3(torch.cat((decoded, skip3), dim=1))
        decoded = F.interpolate(decoded, size=skip2.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.dec2(torch.cat((decoded, skip2), dim=1))
        decoded = F.interpolate(decoded, size=skip1.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.dec1(torch.cat((decoded, skip1), dim=1))

        mask_logits = self.mask_head(decoded)
        class_logits = self.classifier(deepest)
        return {"class_logits": class_logits, "mask_logits": mask_logits}
