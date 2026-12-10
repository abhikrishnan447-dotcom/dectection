"""Estimate joint-model threshold uncertainty by resampling validation source groups."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def _weighted_threshold_metrics(scores, labels, weights, threshold):
    predicted = scores >= threshold
    positive_weight = weights * labels
    negative_weight = weights * (1 - labels)
    tp = float(positive_weight[predicted].sum())
    fn = float(positive_weight[~predicted].sum())
    fp = float(negative_weight[predicted].sum())
    tn = float(negative_weight[~predicted].sum())
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    specificity = tn / max(tn + fp, 1.0)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "threshold": float(threshold),
        "precision_forged": precision,
        "recall_forged": recall,
        "specificity_genuine": specificity,
        "f1_forged": f1,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def _select_threshold(scores, labels, weights, target_recall):
    candidates = np.unique(np.concatenate(([0.0, 1.000001], scores)))
    eligible = []
    for threshold in candidates:
        metrics = _weighted_threshold_metrics(scores, labels, weights, threshold)
        if metrics["recall_forged"] >= target_recall:
            eligible.append(metrics)
    if not eligible:
        raise ValueError("No validation threshold meets the target forged recall.")
    return max(eligible, key=lambda item: (item["precision_forged"], item["threshold"]))


def bootstrap_validation_threshold(rows, target_recall=0.8, iterations=1000, seed=2026):
    if not rows or iterations < 1:
        raise ValueError("Validation rows and a positive iteration count are required.")
    scores = np.asarray([float(row["forged_score"]) for row in rows], dtype=np.float64)
    labels = np.asarray([int(row["true_label"].lower() == "forged") for row in rows], dtype=np.int64)
    group_keys = [(row["dataset"], row["source_group"]) for row in rows]
    grouped = defaultdict(list)
    for index, key in enumerate(group_keys):
        grouped[key].append(index)
    unique_groups = sorted(grouped)
    if len(unique_groups) < 2:
        raise ValueError("At least two independent source groups are needed for bootstrap.")

    point = _select_threshold(
        scores, labels, np.ones(len(rows), dtype=np.float64), target_recall
    )
    rng = random.Random(seed)
    estimates = []
    for _ in range(iterations):
        sampled = Counter(rng.choices(unique_groups, k=len(unique_groups)))
        row_weights = np.asarray([sampled[key] for key in group_keys], dtype=np.float64)
        estimates.append(_select_threshold(scores, labels, row_weights, target_recall))

    def interval(name):
        values = np.asarray([item[name] for item in estimates], dtype=np.float64)
        return {
            "median": float(np.quantile(values, 0.5)),
            "95_percentile_interval": [
                float(np.quantile(values, 0.025)),
                float(np.quantile(values, 0.975)),
            ],
        }

    return {
        "method": "Nonparametric bootstrap resampling validation source groups with replacement.",
        "validation_rows": len(rows),
        "independent_source_groups": len(unique_groups),
        "iterations": iterations,
        "seed": seed,
        "target_forged_recall": target_recall,
        "point_estimate": point,
        "bootstrap_intervals": {
            name: interval(name)
            for name in ("threshold", "precision_forged", "recall_forged", "specificity_genuine", "f1_forged")
        },
        "uses_test_data": False,
        "deployment_threshold_changed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--target-recall", type=float, default=0.8)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 < args.target_recall <= 1:
        parser.error("target-recall must be greater than 0 and at most 1.")

    with args.predictions.open("r", encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    result = bootstrap_validation_threshold(
        rows, target_recall=args.target_recall, iterations=args.iterations, seed=args.seed
    )
    if args.output:
        if args.output.exists():
            raise FileExistsError(f"Refusing to overwrite bootstrap report: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
