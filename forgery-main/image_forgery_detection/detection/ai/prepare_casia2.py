"""Audit CASIA 2.0 folders (Au and Tp) and create a source-group-safe manifest."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from .prepare_casia1 import (
    IMAGE_EXTENSIONS,
    PROJECT_ROOT,
    SPLIT_RATIOS,
    _group_rows,
    _group_split,
    _scan_folder,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "training_data" / "casia2"


def _infer_casia2_subgroup(path):
    """Infer copy_move vs splicing from subfolder or CASIA 2.0 filename prefix."""
    parts = {part.lower() for part in path.parts}
    name = path.name.lower()
    if "cm" in parts or name.startswith(("cm_", "tp_s_")):
        return "copy_move"
    return "splicing"


def _find_au_tp_roots(dataset_root):
    base_root = Path(dataset_root).expanduser().resolve()
    candidates = [base_root]
    if base_root.is_dir():
        children = [child for child in sorted(base_root.iterdir()) if child.is_dir()]
        candidates.extend(children)
        for child in children:
            candidates.extend(grandchild for grandchild in sorted(child.iterdir()) if grandchild.is_dir())
    for candidate in candidates:
        au_dir = candidate / "Au"
        tp_dir = candidate / "Tp"
        if au_dir.is_dir() and tp_dir.is_dir():
            return base_root, au_dir, tp_dir
    raise FileNotFoundError(
        f"Could not find 'Au' and 'Tp' folders under {base_root}. Pass --dataset-root pointing to the CASIA 2.0 folder."
    )


def _casia2_tokens(filename, label):
    stem = Path(filename).stem
    if label == "genuine":
        match = re.fullmatch(r"Au_([a-z]{2,6})_(\d{4,6})", stem, re.IGNORECASE)
        return [f"{match.group(1).lower()}{match.group(2)}"] if match else []
    match = re.search(r"_([a-z]{2,6}\d{4,6})_([a-z]{2,6}\d{4,6})[_.]\d+$", stem, re.IGNORECASE)
    return [value.lower() for value in match.groups()] if match else []


def prepare(dataset_root, output_dir, seed=2026):
    root, au_dir, tp_dir = _find_au_tp_roots(dataset_root)
    output = Path(output_dir).expanduser().resolve()
    errors = []

    au_rows = _scan_folder(au_dir, "authentic", "genuine", root, errors)
    for row in au_rows:
        tokens = _casia2_tokens(Path(row["image_path"]).name, "genuine")
        row["source_tokens"] = ";".join(tokens)
        row["relationship_status"] = "parsed_sources" if tokens else "unparsed_unique_group"

    # Scan Tp recursively and assign CASIA 2.0 subgroup (Tp_S -> copy_move, Tp_D -> splicing).
    tp_rows = _scan_folder(tp_dir, "splicing", "forged", root, errors)
    for row in tp_rows:
        rel_path = Path(row["image_path"])
        row["subgroup"] = _infer_casia2_subgroup(rel_path)
        tokens = _casia2_tokens(rel_path.name, "forged")
        row["source_tokens"] = ";".join(tokens)
        row["relationship_status"] = "parsed_sources" if tokens else "unparsed_unique_group"

    rows = au_rows + tp_rows
    if not rows:
        raise ValueError(f"No readable images found under {root}.")

    missing_refs, group_count = _group_rows(rows)
    _group_split(rows, seed)

    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.csv"
    columns = [
        "image_path", "label", "subgroup", "source_group", "source_tokens",
        "relationship_status", "split", "sha256", "file_size_bytes", "width", "height", "format",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {key: row["file_size"] if key == "file_size_bytes" else row[key] for key in columns}
            for row in rows
        )

    split_report = {
        split: {
            "total": sum(row["split"] == split for row in rows),
            "genuine": sum(row["split"] == split and row["label"] == "genuine" for row in rows),
            "forged": sum(row["split"] == split and row["label"] == "forged" for row in rows),
            "copy_move": sum(row["split"] == split and row["subgroup"] == "copy_move" for row in rows),
            "splicing": sum(row["split"] == split and row["subgroup"] == "splicing" for row in rows),
            "groups": len({row["source_group"] for row in rows if row["split"] == split}),
        }
        for split in SPLIT_RATIOS
    }
    report = {
        "dataset_root": str(root),
        "counts": {
            "labels": dict(Counter(row["label"] for row in rows)),
            "subgroups": dict(Counter(row["subgroup"] for row in rows)),
            "total": len(rows),
        },
        "unreadable_images": errors,
        "missing_authentic_source_tokens_count": len(missing_refs),
        "source_connected_group_count": group_count,
        "split_counts": split_report,
        "split_seed": seed,
        "image_extensions": sorted(IMAGE_EXTENSIONS),
    }
    (output / "inventory.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "inventory": str(output / "inventory.json"), **report}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Root folder containing CASIA 2.0 Au and Tp directories")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    prepare(args.dataset_root, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
