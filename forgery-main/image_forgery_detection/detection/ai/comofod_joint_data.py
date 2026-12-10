"""Grouped CASIA 1.0 + CoMoFoD data preparation for binary/mask learning."""

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASIA_MANIFEST = PROJECT_ROOT / "training_data" / "casia1" / "manifest.csv"
DEFAULT_CASIA_ROOT = Path(r"D:\downloads\CASIA 1.0 dataset")
DEFAULT_COMOFOD_ROOT = Path(r"D:\downloads\CoMoFoD_small_v2")
DEFAULT_OUTPUT = PROJECT_ROOT / "training_data" / "casia-comofod-joint"
MANIFEST_FIELDS = [
    "dataset", "image_path", "mask_path", "label", "mask_valid", "subgroup",
    "source_group", "split", "case_id", "variant",
]
VARIANT_RE = re.compile(r"^(?P<case>\d{3})_(?P<role>[OF])(?:_(?P<variant>[A-Z]{2}\d))?\.((png)|(jpg))$", re.IGNORECASE)
TRANSFORMS = ("translation", "rotation", "scaling", "distortion", "combination")


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _group_objective(assignment, groups, proportions):
    split_counts = {name: Counter() for name in proportions}
    group_counts = Counter()
    case_counts = Counter()
    totals = Counter()
    for name, members in assignment.items():
        group_counts[name] = len(members)
        for group in members:
            case_counts[name] += len(groups[group]["cases"])
            totals.update({key: value for key, value in groups[group]["transform_counts"].items()})
    total_cases = sum(len(value["cases"]) for value in groups.values())
    total_transforms = Counter()
    for value in groups.values():
        total_transforms.update(value["transform_counts"])
    score = 0.0
    for split_name, proportion in proportions.items():
        desired_cases = total_cases * proportion
        score += ((case_counts[split_name] - desired_cases) / max(desired_cases, 1)) ** 2
        for transform in TRANSFORMS:
            desired = total_transforms[transform] * proportion
            actual = sum(
                groups[group]["transform_counts"][transform]
                for group in assignment[split_name]
            )
            score += ((actual - desired) / max(desired, 1)) ** 2
    return score


def _assign_source_splits(groups, seed=2026, attempts=5000):
    """Split source-image SHA groups, balancing manipulation families approximately."""
    names = sorted(groups)
    count = len(names)
    if count < 10:
        raise ValueError("At least 10 distinct CoMoFoD source images are required for grouped splits.")
    train_count = round(count * 0.70)
    validation_count = round(count * 0.15)
    test_count = count - train_count - validation_count
    sizes = {"train": train_count, "validation": validation_count, "test": test_count}
    proportions = {"train": 0.70, "validation": 0.15, "test": 0.15}
    rng = random.Random(seed)
    best_score = None
    best = None
    for _ in range(attempts):
        shuffled = names[:]
        rng.shuffle(shuffled)
        assignment = {
            "train": shuffled[:train_count],
            "validation": shuffled[train_count:train_count + validation_count],
            "test": shuffled[train_count + validation_count:],
        }
        score = _group_objective(assignment, groups, proportions)
        if best_score is None or score < best_score:
            best_score, best = score, assignment
    group_to_split = {
        group: split for split, members in best.items() for group in members
    }
    if any(len(best[name]) != sizes[name] for name in sizes):
        raise RuntimeError("Grouped split assignment failed to preserve requested group counts.")
    return group_to_split, {"objective": best_score, "groups_per_split": sizes}


def _read_casia_rows(path):
    """Read only CASIA train/validation rows; deliberately discard all test rows."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        expected = {"image_path", "label", "subgroup", "source_group", "split"}
        missing = expected - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"CASIA manifest is missing columns: {', '.join(sorted(missing))}")
        rows = []
        for line, raw in enumerate(reader, start=2):
            if raw.get("split") not in {"train", "validation"}:
                continue
            row = {key: (value or "").strip() for key, value in raw.items() if key}
            if row.get("label") not in {"genuine", "forged"}:
                raise ValueError(f"Invalid CASIA class label on manifest line {line}.")
            rows.append({
                "dataset": "casia",
                "image_path": row["image_path"],
                "mask_path": "",
                "label": row["label"],
                "mask_valid": "0",
                "subgroup": row["subgroup"],
                "source_group": f"casia-{row['source_group']}",
                "split": row["split"],
                "case_id": Path(row["image_path"]).name,
                "variant": "BASE",
            })
    if not rows:
        raise ValueError("No CASIA train/validation rows were found.")
    return rows


def _discover_comofod(comofod_root):
    root = Path(comofod_root)
    if not root.is_dir():
        raise FileNotFoundError(f"CoMoFoD root directory does not exist: {root}")
    base_files = list(root.glob("*_O.png"))
    case_ids = sorted(path.stem[:3] for path in base_files)
    if len(case_ids) != 200 or len(set(case_ids)) != 200:
        raise ValueError(f"Expected 200 unique small-category originals; found {len(set(case_ids))}.")

    cases = {}
    source_groups = defaultdict(lambda: {
        "cases": [],
        "transform_counts": Counter(),
    })
    for case_id in case_ids:
        base_original = root / f"{case_id}_O.png"
        base_forged = root / f"{case_id}_F.png"
        binary_mask = root / f"{case_id}_B.png"
        color_mask = root / f"{case_id}_M.png"
        for required in (base_original, base_forged, binary_mask, color_mask):
            if not required.is_file():
                raise FileNotFoundError(f"Required CoMoFoD file is missing: {required.name}")
        with Image.open(base_original) as image:
            image.load()
            if image.size != (512, 512):
                raise ValueError(f"Unexpected base image size for {base_original.name}: {image.size}")
        with Image.open(base_forged) as image:
            image.load()
            if image.size != (512, 512):
                raise ValueError(f"Unexpected base image size for {base_forged.name}: {image.size}")
        with Image.open(binary_mask) as image:
            image.load()
            if image.size != (512, 512):
                raise ValueError(f"Unexpected binary mask size for {binary_mask.name}: {image.size}")

        variants = {}
        for path in root.iterdir():
            match = VARIANT_RE.match(path.name)
            if match and match.group("case") == case_id:
                variant = (match.group("variant") or "BASE").upper()
                variants.setdefault(variant, {})[match.group("role").upper()] = path.name
        if len(variants) != 25:
            raise ValueError(f"{case_id} should have base plus 24 paired variants; found {len(variants)}.")
        if any(set(pair) != {"O", "F"} for pair in variants.values()):
            raise ValueError(f"Original/forged postprocessing pair is incomplete for case {case_id}.")

        source_hash = _file_sha256(base_original)
        source_group = f"comofod-{source_hash}"
        number = int(case_id)
        transform = TRANSFORMS[(number - 1) // 40]
        cases[case_id] = {
            "source_group": source_group,
            "transform": transform,
            "variants": variants,
        }
        source_groups[source_group]["cases"].append(case_id)
        source_groups[source_group]["transform_counts"][transform] += 1
    return cases, source_groups


def _write_rows(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def prepare(casia_manifest, casia_root, comofod_root, output, seed=2026, attempts=5000):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset-preparation output: {output}")
    casia_root = Path(casia_root).resolve()
    comofod_root = Path(comofod_root).resolve()
    casia_rows = _read_casia_rows(casia_manifest)
    cases, source_groups = _discover_comofod(comofod_root)
    group_to_split, split_info = _assign_source_splits(source_groups, seed, attempts)

    rows = list(casia_rows)
    for case_id, case in sorted(cases.items()):
        split = group_to_split[case["source_group"]]
        for variant, pair in sorted(case["variants"].items()):
            for role in ("O", "F"):
                is_forged = role == "F"
                rows.append({
                    "dataset": "comofod",
                    "image_path": pair[role],
                    "mask_path": f"{case_id}_B.png" if is_forged else "",
                    "label": "forged" if is_forged else "genuine",
                    "mask_valid": "1",
                    "subgroup": case["transform"],
                    "source_group": case["source_group"],
                    "split": split,
                    "case_id": case_id,
                    "variant": variant,
                })

    grouped_splits = defaultdict(set)
    for row in rows:
        grouped_splits[(row["dataset"], row["source_group"])].add(row["split"])
    if any(len(values) != 1 for values in grouped_splits.values()):
        raise RuntimeError("A source-connected group crosses a split; refusing to write manifest.")
    if any(row["dataset"] == "casia" and row["split"] == "test" for row in rows):
        raise RuntimeError("CASIA test rows must not be included in the joint training manifest.")

    output.mkdir(parents=True, exist_ok=False)
    _write_rows(output / "manifest.csv", rows)
    report = {
        "dataset_root_casia": str(casia_root),
        "dataset_root_comofod": str(comofod_root),
        "casia_test_rows_included": False,
        "comofod_case_count": len(cases),
        "comofod_unique_original_sha256_groups": len(source_groups),
        "split_seed": seed,
        "split_search_attempts": attempts,
        "split_objective": split_info["objective"],
        "source_groups_per_split": split_info["groups_per_split"],
        "counts": {},
        "transform_counts_by_split": {},
        "group_leak_check": "passed: all exact-content original source groups and their derived images stay in one split",
        "mask_policy": "CoMoFoD B masks; grayscale >= 128 is forged; original CoMoFoD images use all-zero masks; CASIA localization loss is masked out.",
        "postprocessing_policy": "Each case has 25 paired O/F variants. Training samples one shared variant index per case per epoch; validation and test can enumerate all variants.",
    }
    for split in ("train", "validation", "test"):
        subset = [row for row in rows if row["split"] == split]
        report["counts"][split] = {
            "total_rows": len(subset),
            "casia_images": sum(row["dataset"] == "casia" for row in subset),
            "comofod_images": sum(row["dataset"] == "comofod" for row in subset),
            "genuine": sum(row["label"] == "genuine" for row in subset),
            "forged": sum(row["label"] == "forged" for row in subset),
            "source_groups": len({row["source_group"] for row in subset}),
            "comofod_cases": len({row["case_id"] for row in subset if row["dataset"] == "comofod"}),
        }
        report["transform_counts_by_split"][split] = dict(Counter(
            row["subgroup"] for row in subset
            if row["dataset"] == "comofod" and row["label"] == "forged"
        ))
    (output / "inventory.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--casia-manifest", type=Path, default=DEFAULT_CASIA_MANIFEST)
    parser.add_argument("--casia-root", type=Path, default=DEFAULT_CASIA_ROOT)
    parser.add_argument("--comofod-root", type=Path, default=DEFAULT_COMOFOD_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--attempts", type=int, default=5000)
    args = parser.parse_args()
    print(json.dumps(prepare(
        args.casia_manifest, args.casia_root, args.comofod_root,
        args.output, args.seed, args.attempts,
    ), indent=2))
