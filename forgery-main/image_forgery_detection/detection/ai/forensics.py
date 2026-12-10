"""Shared forensic preprocessing helpers (ELA, lossless geometry, safe augmentation)."""

from io import BytesIO
import random

from PIL import Image, ImageChops, ImageOps


ELA_QUALITY = 90
ELA_SCALE = 15.0


def letterbox_geometry(width, height, size):
    """Return (resized_width, resized_height, left_pad, top_pad) for square letterboxing."""
    scale = min(size / max(width, 1), size / max(height, 1))
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    return new_width, new_height, (size - new_width) // 2, (size - new_height) // 2


def letterbox_rgb(image, size, fill=(127, 127, 127)):
    """EXIF-transpose, convert to RGB, resize preserving aspect ratio, and center-pad."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    resized_width, resized_height, left, top = letterbox_geometry(rgb.width, rgb.height, size)
    resized = rgb.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, (left, top))
    return canvas


def compute_ela_image(image, quality=ELA_QUALITY, scale=ELA_SCALE):
    """Compute Error Level Analysis (ELA) residual via in-memory JPEG recompression.

    Forged/spliced regions often exhibit different JPEG quantization error levels
    than authentic surrounding pixels.
    """
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    buffer = BytesIO()
    rgb.save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)
    with Image.open(buffer) as recompressed:
        recompressed_rgb = recompressed.convert("RGB")
    diff = ImageChops.difference(rgb, recompressed_rgb)
    lut = [min(255, round(value * scale)) for value in range(256)] * 3
    return diff.point(lut)


def lossless_augment(image, mask=None, rng=None):
    """Apply interpolation-free flips and 90-degree rotations to preserve pixel noise."""
    generator = rng if rng is not None else random
    if generator.random() < 0.5:
        image = ImageOps.mirror(image)
        if mask is not None:
            mask = ImageOps.mirror(mask)
    if generator.random() < 0.5:
        image = ImageOps.flip(image)
        if mask is not None:
            mask = ImageOps.flip(mask)
    quarter_turns = generator.randrange(4)
    if quarter_turns:
        transpose = (
            Image.Transpose.ROTATE_90,
            Image.Transpose.ROTATE_180,
            Image.Transpose.ROTATE_270,
        )[quarter_turns - 1]
        image = image.transpose(transpose)
        if mask is not None:
            mask = mask.transpose(transpose)
    return (image, mask) if mask is not None else image
