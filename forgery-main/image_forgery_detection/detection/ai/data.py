"""Manifest-backed DEFACTO dataset loader and leakage-safe group splitting."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
import random
from io import BytesIO

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.utils.data import Dataset

from .forensics import compute_ela_image, letterbox_geometry, lossless_augment
from .network import CLASS_NAMES


LABEL_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
REQUIRED_COLUMNS = {"image_path", "label", "source_group"}
VALID_SPLITS = {"train", "validation", "test"}


def read_manifest(path):
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = set(reader.fieldnames or ())
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
        rows = []
        for line_number, raw in enumerate(reader, start=2):
            row = {key: (value or "").strip() for key, value in raw.items() if key}
            if row.get("label") not in LABEL_TO_INDEX:
                raise ValueError(f"Invalid label on manifest line {line_number}.")
            if not row.get("image_path") or not row.get("source_group"):
                raise ValueError(f"Image path and source_group are required on line {line_number}.")
            row.setdefault("mask_path", "")
            row.setdefault("split", "")
            if row["label"] != "original" and not row["mask_path"]:
                raise ValueError(f"A tampering mask is required on manifest line {line_number}.")
            if row["split"] and row["split"] not in VALID_SPLITS:
                raise ValueError(f"Invalid split on manifest line {line_number}.")
            rows.append(row)
    if not rows:
        raise ValueError("The dataset manifest contains no samples.")
    return rows


def _group_counts(rows):
    groups = defaultdict(Counter)
    for row in rows:
        groups[row["source_group"]][row["label"]] += 1
    return groups


def assign_group_splits(rows, seed=2147483647):
    """Assign whole source groups to 80/10/10 splits, approximately by class."""
    groups = _group_counts(rows)
    if len(groups) < 3:
        raise ValueError("At least three distinct source_group values are required for train/validation/test.")

    proportions = {"train": 0.8, "validation": 0.1, "test": 0.1}
    totals = Counter()
    for counts in groups.values():
        totals.update(counts)
    targets = {
        split: {label: totals[label] * proportion for label in LABEL_TO_INDEX}
        for split, proportion in proportions.items()
    }
    assigned = {split: Counter() for split in proportions}
    group_counts = Counter()
    rng = random.Random(seed)
    group_ids = list(groups)
    rng.shuffle(group_ids)
    group_ids.sort(key=lambda group_id: sum(groups[group_id].values()), reverse=True)
    group_assignment = {}

    for group_id in group_ids:
        group_labels = groups[group_id]
        best_split = None
        best_score = None
        for split, proportion in proportions.items():
            candidate = assigned[split] + group_labels
            class_error = sum(
                ((candidate[label] - targets[split][label]) / max(targets[split][label], 1.0)) ** 2
                for label in LABEL_TO_INDEX
            )
            target_group_count = len(groups) * proportion
            group_error = ((group_counts[split] + 1 - target_group_count) / max(target_group_count, 1.0)) ** 2
            score = class_error + 0.15 * group_error
            if best_score is None or score < best_score:
                best_score = score
                best_split = split
        group_assignment[group_id] = best_split
        assigned[best_split].update(group_labels)
        group_counts[best_split] += 1

    if set(group_assignment.values()) != VALID_SPLITS:
        raise ValueError("Could not populate all dataset splits; add more source groups.")
    for row in rows:
        row["split"] = group_assignment[row["source_group"]]
    validate_group_splits(rows)
    return rows


def validate_group_splits(rows):
    seen = defaultdict(set)
    for row in rows:
        if row.get("split"):
            seen[row["source_group"]].add(row["split"])
    leaked = [group_id for group_id, splits in seen.items() if len(splits) > 1]
    if leaked:
        raise ValueError(f"Source groups cross data splits ({len(leaked)} group(s)); fix the manifest before training.")


def write_manifest(path, rows):
    path = Path(path)
    fieldnames = ["image_path", "mask_path", "label", "source_group", "split"]
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fieldnames} for row in rows)


def _resolve(root, value):
    candidate = Path(value)
    return candidate if candidate.is_absolute() else Path(root) / candidate


def _letterbox(image, size, resample, fill=None):
    width, height = image.size
    new_width, new_height, left, top = letterbox_geometry(width, height, size)
    resized = image.resize((new_width, new_height), resample=resample)
    canvas_fill = fill if fill is not None else (0 if image.mode == "L" else (127, 127, 127))
    canvas = Image.new(image.mode, (size, size), canvas_fill)
    canvas.paste(resized, (left, top))
    return canvas


class ForensicsDataset(Dataset):
    def __init__(self, rows, root, split="train", image_size=384, augment=False, use_ela=False):
        if split not in VALID_SPLITS:
            raise ValueError(f"Unsupported split: {split}")
        self.rows = [row for row in rows if row["split"] == split]
        self.root = Path(root)
        self.image_size = image_size
        self.augment = augment
        self.use_ela = bool(use_ela)

    @classmethod
    def for_split(cls, rows, root, split, image_size=512, augment=False, use_ela=False):
        if split not in VALID_SPLITS:
            raise ValueError(f"Unsupported split: {split}")
        return cls(rows, root, split=split, image_size=image_size, augment=augment, use_ela=use_ela)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = _resolve(self.root, row["image_path"])
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")

        if row["mask_path"]:
            mask_path = _resolve(self.root, row["mask_path"])
            with Image.open(mask_path) as source:
                mask = source.convert("L").resize(image.size, Image.Resampling.NEAREST)
        else:
            mask = Image.new("L", image.size, 0)
        if row["label"] != "original" and mask.getbbox() is None:
            raise ValueError(f"The tampering mask for {image_path.name} contains no positive pixels.")

        if self.augment:
            image, mask = lossless_augment(image, mask)
            if random.random() < 0.25:
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
            if random.random() < 0.25:
                compressed = BytesIO()
                image.save(compressed, format="JPEG", quality=random.randint(45, 95))
                compressed.seek(0)
                with Image.open(compressed) as jpeg:
                    image = jpeg.convert("RGB")

        ela_image = compute_ela_image(image) if self.use_ela else None
        image = _letterbox(image, self.image_size, Image.Resampling.BILINEAR)
        mask = _letterbox(mask, self.image_size, Image.Resampling.NEAREST)

        rgb = np.asarray(image, dtype=np.float32) / 255.0
        if ela_image is not None:
            ela_canvas = _letterbox(ela_image, self.image_size, Image.Resampling.BILINEAR, fill=(0, 0, 0))
            ela = np.asarray(ela_canvas, dtype=np.float32) / 255.0
            combined = np.concatenate((rgb, ela), axis=2)
        else:
            combined = rgb
        mask_array = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)
        image_tensor = torch.from_numpy(combined.transpose(2, 0, 1).copy())
        mask_tensor = torch.from_numpy(mask_array[None, ...].copy())
        label = LABEL_TO_INDEX[row["label"]]
        return image_tensor, torch.tensor(label, dtype=torch.long), mask_tensor


def class_counts(rows, split):
    return Counter(row["label"] for row in rows if row["split"] == split)
