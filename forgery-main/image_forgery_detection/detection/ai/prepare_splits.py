"""Create a deterministic train/validation/test CSV split by source group."""

import argparse
from pathlib import Path

from .data import assign_group_splits, read_manifest, write_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV with image_path, mask_path, label, source_group")
    parser.add_argument("--output", type=Path, help="Output split CSV (default: <manifest>.split.csv)")
    parser.add_argument("--seed", type=int, default=2147483647)
    args = parser.parse_args()

    rows = assign_group_splits(read_manifest(args.manifest), seed=args.seed)
    output = args.output or args.manifest.with_name(f"{args.manifest.stem}.split.csv")
    write_manifest(output, rows)
    print(f"Wrote group-safe split manifest: {output}")


if __name__ == "__main__":
    main()
