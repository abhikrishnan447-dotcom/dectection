"""Manifest validation and PyTorch dataset for CASIA binary classification."""

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .mobilenetv2 import CLASS_NAMES, IMAGE_SIZE, prepare_sample_tensor


SPLITS = {"train", "validation", "test"}
LABEL_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
REQUIRED_COLUMNS = {"image_path", "label", "subgroup", "source_group", "split"}


def read_manifest(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
        rows = []
        for line, raw in enumerate(reader, start=2):
            row = {key: (value or "").strip() for key, value in raw.items() if key}
            if row.get("label") not in LABEL_TO_INDEX:
                raise ValueError(f"Invalid binary label on manifest line {line}.")
            if row.get("subgroup") not in {"authentic", "copy_move", "splicing"}:
                raise ValueError(f"Invalid subgroup on manifest line {line}.")
            if row.get("split") not in SPLITS or not row.get("source_group"):
                raise ValueError(f"Missing or invalid split/source group on manifest line {line}.")
            if (row["label"] == "genuine") != (row["subgroup"] == "authentic"):
                raise ValueError(f"Binary label and subgroup disagree on manifest line {line}.")
            rows.append(row)
    if not rows:
        raise ValueError("The CASIA manifest is empty.")
    group_splits = {}
    for row in rows:
        group_splits.setdefault(row["source_group"], set()).add(row["split"])
    if any(len(splits) != 1 for splits in group_splits.values()):
        raise ValueError("A source-connected group crosses dataset splits; refusing to train.")
    for split in SPLITS:
        labels = {row["label"] for row in rows if row["split"] == split}
        if labels != set(CLASS_NAMES):
            raise ValueError(f"The {split} split must contain both Genuine and Forged samples.")
    return rows


class Casia1Dataset(Dataset):
    def __init__(self, rows, data_root, split, training=False, image_size=IMAGE_SIZE, use_ela=False):
        self.rows = [row for row in rows if row["split"] == split]
        self.data_root = Path(data_root)
        self.split = split
        self.training = training
        self.image_size = int(image_size)
        self.use_ela = bool(use_ela)
        if not self.rows:
            raise ValueError(f"The {split} split has no images.")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = self.data_root / image_path
        if not image_path.is_file():
            raise FileNotFoundError(f"Manifest image is missing: {image_path}")
        with Image.open(image_path) as opened:
            opened.load()
            tensor = prepare_sample_tensor(
                opened,
                image_size=self.image_size,
                use_ela=self.use_ela,
                training=self.training,
            )
        return (
            tensor,
            LABEL_TO_INDEX[row["label"]],
            row["subgroup"],
        )
