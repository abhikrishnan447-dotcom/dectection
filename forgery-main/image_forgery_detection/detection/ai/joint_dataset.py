"""Joint binary/localization dataset for CASIA 1.0 and CoMoFoD small."""

import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from .forensics import lossless_augment
from .joint_mobilenet_localizer import IMAGENET_MEAN, IMAGENET_STD, JOINT_IMAGE_SIZE


JOINT_SPLITS = {"train", "validation", "test"}
LABEL_TO_INDEX = {"genuine": 0, "forged": 1}


def read_joint_manifest(path):
    required = {
        "dataset", "image_path", "mask_path", "label", "mask_valid",
        "subgroup", "source_group", "split", "case_id", "variant",
    }
    with Path(path).open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Joint manifest is missing columns: {', '.join(sorted(missing))}")
        rows = []
        for line, raw in enumerate(reader, start=2):
            row = {key: (value or "").strip() for key, value in raw.items() if key}
            if row["dataset"] not in {"casia", "comofod"}:
                raise ValueError(f"Invalid dataset name on manifest line {line}.")
            if row["split"] not in JOINT_SPLITS or row["label"] not in LABEL_TO_INDEX:
                raise ValueError(f"Invalid split or class label on manifest line {line}.")
            if row["dataset"] == "casia" and row["split"] == "test":
                raise ValueError("The already-seen CASIA test split must not enter this pipeline.")
            if row["dataset"] == "casia" and row["mask_valid"] != "0":
                raise ValueError("CASIA mask supervision is unavailable; mask_valid must be 0.")
            if row["dataset"] == "comofod" and row["mask_valid"] != "1":
                raise ValueError("CoMoFoD examples must include localization supervision.")
            rows.append(row)
    if not rows:
        raise ValueError("The joint manifest has no rows.")
    splits_by_group = defaultdict(set)
    for row in rows:
        splits_by_group[(row["dataset"], row["source_group"])].add(row["split"])
    leaked = [group for group, splits in splits_by_group.items() if len(splits) != 1]
    if leaked:
        raise ValueError(f"{len(leaked)} source group(s) cross dataset splits.")
    for split in ("train", "validation", "test"):
        if not any(row["split"] == split and row["dataset"] == "comofod" for row in rows):
            raise ValueError(f"CoMoFoD has no {split} rows.")
    return rows


def _letterbox(image, image_size, mask=False):
    width, height = image.size
    scale = min(image_size / max(width, 1), image_size / max(height, 1))
    resized = (max(1, round(width * scale)), max(1, round(height * scale)))
    interpolation = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
    image = image.resize(resized, interpolation)
    fill = 0 if mask else (127, 127, 127)
    mode = "L" if mask else "RGB"
    canvas = Image.new(mode, (image_size, image_size), fill)
    left = (image_size - resized[0]) // 2
    top = (image_size - resized[1]) // 2
    canvas.paste(image, (left, top))
    return canvas


def _augment_pair(image, mask, rng):
    """Apply lossless flips and 90-degree rotations without interpolation blur."""
    return lossless_augment(image, mask, rng=rng)


class JointImageDataset(Dataset):
    """CASIA train/val labels plus grouped CoMoFoD paired variants."""

    def __init__(
        self,
        rows,
        split,
        casia_root,
        comofod_root,
        image_size=JOINT_IMAGE_SIZE,
        training=False,
        variant_mode="base",
        seed=2026,
    ):
        if split not in JOINT_SPLITS:
            raise ValueError(f"Unsupported split: {split}")
        if variant_mode not in {"sample", "base", "all"}:
            raise ValueError(f"Unsupported variant mode: {variant_mode}")
        self.rows = [row for row in rows if row["split"] == split]
        self.split = split
        self.casia_root = Path(casia_root)
        self.comofod_root = Path(comofod_root)
        self.image_size = image_size
        self.training = training
        self.variant_mode = variant_mode
        self.seed = seed
        self.epoch = 0
        self.epoch_choices = {}

        if self.training and split != "train":
            raise ValueError("Augmentation and variant sampling are allowed only for train.")
        if self.training and variant_mode != "sample":
            raise ValueError("Training must sample one paired variant per CoMoFoD case each epoch.")
        if not self.training and variant_mode == "sample":
            raise ValueError("Sampled variants are reserved for training.")

        self.casia_rows = [row for row in self.rows if row["dataset"] == "casia"]
        self.case_rows = defaultdict(lambda: defaultdict(dict))
        comofod_rows = [row for row in self.rows if row["dataset"] == "comofod"]
        for row in comofod_rows:
            self.case_rows[row["case_id"]][Path(row["image_path"]).stem.split("_")[1][0]][row["variant"]] = row
        if self.training:
            for case_id, role_rows in self.case_rows.items():
                if set(role_rows) != {"O", "F"} or set(role_rows["O"]) != set(role_rows["F"]):
                    raise ValueError(f"CoMoFoD pair variants do not match for case {case_id}.")
            self.case_ids = sorted(self.case_rows)
            self.set_epoch(0)
            self.length = len(self.casia_rows) + 2 * len(self.case_ids)
        else:
            if variant_mode == "base":
                self.comofod_rows = [row for row in comofod_rows if row["variant"] == "BASE"]
            else:
                self.comofod_rows = comofod_rows
            self.rows = self.casia_rows + self.comofod_rows
            self.length = len(self.rows)
        if not self.length:
            raise ValueError(f"The {split} split is empty.")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        rng = random.Random(self.seed + self.epoch)
        for case_id, role_rows in self.case_rows.items():
            variants = sorted(role_rows["O"])
            self.epoch_choices[case_id] = rng.choice(variants)

    def __len__(self):
        return self.length

    def _resolve_row(self, index):
        if not self.training:
            return self.rows[index]
        if index < len(self.casia_rows):
            return self.casia_rows[index]
        pair_index = index - len(self.casia_rows)
        case_id = self.case_ids[pair_index // 2]
        role = "O" if pair_index % 2 == 0 else "F"
        variant = self.epoch_choices[case_id]
        return self.case_rows[case_id][role][variant]

    def _rooted_path(self, row, field):
        relative = row[field]
        root = self.casia_root if row["dataset"] == "casia" else self.comofod_root
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Manifest image is missing: {path}")
        return path

    def __getitem__(self, index):
        row = self._resolve_row(index)
        image_path = self._rooted_path(row, "image_path")
        with Image.open(image_path) as opened:
            opened.load()
            image = ImageOps.exif_transpose(opened).convert("RGB")

        mask_valid = row["mask_valid"] == "1"
        if mask_valid and row["mask_path"]:
            mask_path = self._rooted_path(row, "mask_path")
            with Image.open(mask_path) as opened:
                opened.load()
                raw_mask = ImageOps.exif_transpose(opened).convert("L")
                binary = raw_mask.point(lambda value: 255 if value >= 128 else 0)
        else:
            binary = Image.new("L", image.size, 0)

        image = _letterbox(image, self.image_size, mask=False)
        binary = _letterbox(binary, self.image_size, mask=True)
        if self.training:
            seed_material = f"{self.seed}:{self.epoch}:{row['source_group']}:{row['case_id']}:{row['variant']}:{row['image_path']}"
            digest = hashlib.sha256(seed_material.encode("utf-8")).digest()
            local_seed = int.from_bytes(digest[:8], "little")
            image, binary = _augment_pair(image, binary, random.Random(local_seed))

        image_tensor = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
        mask_tensor = TF.to_tensor(binary)
        return {
            "image": image_tensor,
            "label": LABEL_TO_INDEX[row["label"]],
            "mask": mask_tensor,
            "mask_valid": mask_valid,
            "subgroup": row["subgroup"],
            "dataset": row["dataset"],
            "source_group": row["source_group"],
            "filename": Path(row["image_path"]).name,
            "case_id": row["case_id"],
            "variant": row["variant"],
        }
