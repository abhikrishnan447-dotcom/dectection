"""Audit CASIA 1.0's extracted folders and create a deterministic grouped split.

Only the extracted Au, Tp/CM and Tp/Sp directories are read. Archives are
deliberately ignored because they duplicate those extracted images.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re

from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = Path(r"D:\downloads\CASIA 1.0 dataset")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "training_data" / "casia1"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EXPECTED_COUNTS = {"genuine": 800, "copy_move": 470, "splicing": 451}
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


class DisjointSet:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left, right):
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            # Stable root selection makes manifests reproducible across runs.
            first, second = sorted((left_root, right_root))
            self.parent[second] = first


def _relative(path, root):
    return path.resolve().relative_to(root.resolve()).as_posix()


def _source_tokens(filename):
    """Read the two CASIA source IDs immediately before the trailing edit ID."""
    stem = Path(filename).stem
    # A small number of CASIA 1.0 filenames use a dot before the edit serial.
    match = re.search(r"_([a-z]{3,5}\d{4})_([a-z]{3,5}\d{4})[_.]\d+$", stem, re.IGNORECASE)
    if not match:
        return []
    return [value.lower() for value in match.groups()]


def _authentic_token(filename):
    match = re.fullmatch(r"Au_([a-z]{3,5})_(\d{4})", Path(filename).stem, re.IGNORECASE)
    return f"{match.group(1).lower()}{match.group(2)}" if match else None


def _listed_names(path):
    if not path.is_file():
        return []
    return [line.strip().split()[0] for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def _scan_folder(folder, subgroup, label, root, errors):
    rows = []
    files = sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    for path in files:
        rel = _relative(path, root)
        try:
            with Image.open(path) as image:
                image_format = image.format or "unknown"
                width, height = image.size
                image.verify()
            with Image.open(path) as image:
                image.load()
                if image.width < 1 or image.height < 1:
                    raise ValueError("empty image dimensions")
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            errors.append({"path": rel, "error": type(exc).__name__})
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        tokens = [_authentic_token(path.name)] if label == "genuine" else _source_tokens(path.name)
        tokens = [token for token in tokens if token]
        rows.append({
            "image_path": rel,
            "label": label,
            "subgroup": subgroup,
            "source_tokens": ";".join(tokens),
            "relationship_status": "parsed_sources" if tokens else "unparsed_unique_group",
            "source_group": "",
            "split": "",
            "sha256": digest,
            "file_size": path.stat().st_size,
            "width": width,
            "height": height,
            "format": image_format,
        })
    return rows


def _group_rows(rows):
    dsu = DisjointSet()
    for row in rows:
        sample = f"sample:{row['image_path']}"
        tokens = [token for token in row["source_tokens"].split(";") if token]
        for token in tokens:
            source_node = f"source:{token}"
            dsu.union(sample, source_node)
    digest_to_sample = {}
    for row in rows:
        sample = f"sample:{row['image_path']}"
        previous = digest_to_sample.setdefault(row["sha256"], sample)
        dsu.union(sample, previous)

    existing_authentic = {_authentic_token(Path(row["image_path"]).name) for row in rows if row["label"] == "genuine"}
    missing_reference_tokens = set()
    for row in rows:
        if row["label"] == "genuine":
            continue
        tokens = [token for token in row["source_tokens"].split(";") if token]
        missing_reference_tokens.update(token for token in tokens if token not in existing_authentic)
        if not tokens:
            row["relationship_status"] = "unparsed_unique_group"
    for row in rows:
        sample = f"sample:{row['image_path']}"
        row["source_group"] = dsu.find(sample)
        tokens = [token for token in row["source_tokens"].split(";") if token]
        if row["label"] != "genuine" and tokens and any(token not in existing_authentic for token in tokens):
            row["relationship_status"] = "source_reference_not_in_Au"
    return sorted(missing_reference_tokens), len(set(row["source_group"] for row in rows))


def _group_split(rows, seed):
    groups = defaultdict(Counter)
    for row in rows:
        groups[row["source_group"]][row["label"]] += 1
        groups[row["source_group"]][row["subgroup"]] += 1
    if len(groups) < len(SPLIT_RATIOS):
        raise ValueError(f"Only {len(groups)} source-connected groups; cannot form three nonempty splits safely.")

    totals = Counter()
    for count in groups.values():
        totals.update(count)
    targets = {name: {label: totals[label] * ratio for label in totals} for name, ratio in SPLIT_RATIOS.items()}
    assigned = {name: Counter() for name in SPLIT_RATIOS}
    order = list(groups)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda key: sum(groups[key].values()), reverse=True)
    assignment = {}
    for group in order:
        best, best_score = None, None
        for split, ratio in SPLIT_RATIOS.items():
            proposed = assigned[split] + groups[group]
            features = [name for name in totals if groups[group][name] > 0]
            # Allocate whole components by progress toward each split's own quota.
            # This avoids filling 15% splits first simply because their absolute
            # target counts are smaller than the training split.
            score = sum(
                (proposed[name] / max(targets[split][name], 1)) ** 2
                for name in features
            ) / max(len(features), 1)
            total = proposed["genuine"] + proposed["forged"]
            score += 0.5 * (total / max((totals["genuine"] + totals["forged"]) * ratio, 1)) ** 2
            if best_score is None or score < best_score:
                best, best_score = split, score
        assignment[group] = best
        assigned[best].update(groups[group])

    # Ensure every split includes both binary classes when the group graph allows it.
    for label in totals:
        for split in SPLIT_RATIOS:
            if assigned[split][label]:
                continue
            candidates = [g for g in order if assignment[g] != split and groups[g][label] > 0]
            if not candidates:
                raise ValueError(f"Cannot place {label} samples in {split} without splitting a related source group.")
            candidate = min(candidates, key=lambda g: sum(groups[g].values()))
            old = assignment[candidate]
            assigned[old].subtract(groups[candidate])
            assignment[candidate] = split
            assigned[split].update(groups[candidate])

    if set(assignment.values()) != set(SPLIT_RATIOS):
        raise ValueError("A split is empty after grouping; review source relationships before training.")
    for row in rows:
        row["split"] = assignment[row["source_group"]]
    validate_split_leakage(rows)
    for split in SPLIT_RATIOS:
        if not {"genuine", "forged"}.issubset({row["label"] for row in rows if row["split"] == split}):
            raise ValueError(f"Both classes are not represented in {split}.")


def validate_split_leakage(rows):
    group_splits = defaultdict(set)
    for row in rows:
        group_splits[row["source_group"]].add(row["split"])
    leaked = [group for group, splits in group_splits.items() if len(splits) > 1]
    if leaked:
        raise ValueError(f"{len(leaked)} source-connected groups cross splits.")


def prepare(dataset_root, output_dir, seed=2026):
    root, output = Path(dataset_root).expanduser().resolve(), Path(output_dir).expanduser().resolve()
    folders = {
        "Au": (root / "Au", "authentic", "genuine"),
        "Tp/CM": (root / "Tp" / "CM", "copy_move", "forged"),
        "Tp/Sp": (root / "Tp" / "Sp", "splicing", "forged"),
    }
    missing_folders = [name for name, (path, _, _) in folders.items() if not path.is_dir()]
    if missing_folders:
        raise FileNotFoundError(f"Required extracted folders are missing: {', '.join(missing_folders)}")

    errors, rows = [], []
    folder_counts = {}
    for name, (folder, subgroup, label) in folders.items():
        scanned = _scan_folder(folder, subgroup, label, root, errors)
        rows.extend(scanned)
        folder_counts[name] = len(scanned)
    subgroup_counts = Counter(row["subgroup"] for row in rows)
    expected_subgroups = {"authentic": 800, "copy_move": 470, "splicing": 451}
    count_mismatches = {name: {"expected": expected, "found": subgroup_counts.get(name, 0)}
                        for name, expected in expected_subgroups.items()
                        if subgroup_counts.get(name, 0) != expected}

    authentic_list = set(_listed_names(root / "Authentic_list.txt"))
    actual_au = {Path(row["image_path"]).name for row in rows if row["label"] == "genuine"}
    cm_list = set(_listed_names(root / "Original_CopyMove_list.txt"))
    sp_list = set(_listed_names(root / "Original_Splicing_list.txt"))
    actual_cm = {Path(row["image_path"]).name for row in rows if row["subgroup"] == "copy_move"}
    actual_sp = {Path(row["image_path"]).name for row in rows if row["subgroup"] == "splicing"}
    list_mismatches = {
        "Au": {"listed_only": sorted(authentic_list - actual_au), "folder_only": sorted(actual_au - authentic_list)},
        "Tp/CM": {"listed_only": sorted(cm_list - actual_cm), "folder_only": sorted(actual_cm - cm_list)},
        "Tp/Sp": {"listed_only": sorted(sp_list - actual_sp), "folder_only": sorted(actual_sp - sp_list)},
    }
    zip_archives = sorted(path.name for path in root.glob("*.zip"))
    mask_files = sorted(path.relative_to(root).as_posix() for path in root.rglob("*")
                        if path.is_file() and re.search(r"(^|[/\\])Gt([/\\]|$)|mask", str(path), re.IGNORECASE))
    missing_refs, group_count = _group_rows(rows)
    _group_split(rows, seed)

    # Persist relative paths so the prepared data stays portable when moved with the dataset.
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.csv"
    columns = ["image_path", "label", "subgroup", "source_group", "source_tokens",
               "relationship_status", "split", "sha256", "file_size_bytes", "width", "height", "format"]
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row["file_size"] if key == "file_size_bytes" else row[key] for key in columns}
                          for row in rows)

    split_report = {split: {
        "total": sum(row["split"] == split for row in rows),
        "genuine": sum(row["split"] == split and row["label"] == "genuine" for row in rows),
        "forged": sum(row["split"] == split and row["label"] == "forged" for row in rows),
        "copy_move": sum(row["split"] == split and row["subgroup"] == "copy_move" for row in rows),
        "splicing": sum(row["split"] == split and row["subgroup"] == "splicing" for row in rows),
        "groups": len({row["source_group"] for row in rows if row["split"] == split}),
    } for split in SPLIT_RATIOS}
    duplicate_groups = defaultdict(list)
    for row in rows:
        duplicate_groups[row["sha256"]].append(row["image_path"])
    duplicate_groups = [paths for paths in duplicate_groups.values() if len(paths) > 1]
    unresolved = [row["image_path"] for row in rows if row["relationship_status"] == "unparsed_unique_group"]
    report = {
        "dataset_root": str(root),
        "image_source_policy": "Extracted Au, Tp/CM, Tp/Sp folders only; ZIP files excluded.",
        "counts": {"folders": folder_counts, "subgroups": dict(subgroup_counts),
                   "labels": dict(Counter(row["label"] for row in rows)), "total": len(rows)},
        "expected_count_mismatches": count_mismatches,
        "formats": dict(Counter(row["format"] for row in rows)),
        "image_dimensions": dict(Counter(f"{row['width']}x{row['height']}" for row in rows)),
        "total_extracted_image_bytes": sum(row["file_size"] for row in rows),
        "file_size_bytes": {
            "minimum": min((row["file_size"] for row in rows), default=0),
            "maximum": max((row["file_size"] for row in rows), default=0),
            "mean": round(sum(row["file_size"] for row in rows) / max(len(rows), 1), 2),
        },
        "unreadable_images": errors,
        "exact_duplicate_hash_groups": duplicate_groups,
        "zip_archives_excluded": zip_archives,
        "ground_truth_masks_found": bool(mask_files),
        "mask_paths_found": mask_files,
        "filename_list_comparison": list_mismatches,
        "missing_authentic_source_tokens": missing_refs,
        "relationship_status_counts": dict(Counter(row["relationship_status"] for row in rows)),
        "source_relationship_unparsed_files": unresolved,
        "source_connected_group_count": group_count,
        "split_ratios": SPLIT_RATIOS,
        "split_counts": split_report,
        "leakage_check": "passed: each connected source/target component and exact-duplicate group is in one split",
        "relationship_policy": "Union each forged file with both parsed source IDs; union matching Au source images and exact-content duplicates. For files with unparseable IDs, retain the image in a unique group and report it; no label is invented.",
        "filename_list_note": "Physical extracted files define inclusion. The known Sp filename discrepancy is recorded here and the physical readable file remains included without renaming.",
        "split_seed": seed,
    }
    (output / "inventory.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if errors:
        raise ValueError(f"Found {len(errors)} unreadable image(s); inventory written but do not train until reviewed.")
    if count_mismatches:
        raise ValueError(f"Image counts differ from the supplied inventory: {count_mismatches}")
    print(json.dumps({"manifest": str(manifest_path), "inventory": str(output / "inventory.json"), **report}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    prepare(args.dataset_root, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
