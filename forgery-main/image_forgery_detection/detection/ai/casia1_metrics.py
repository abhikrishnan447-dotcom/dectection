"""Binary and subgroup metrics, temperature scaling, and threshold tuning."""

from collections import Counter

import torch
from torch.nn import functional as F

from .mobilenetv2 import CLASS_NAMES


def fit_temperature(logits, targets):
    """Grid-search a scalar temperature on validation logits only."""
    candidates = torch.linspace(0.5, 5.0, 91)
    losses = [float(F.cross_entropy(logits / value, targets)) for value in candidates]
    return float(candidates[min(range(len(losses)), key=losses.__getitem__)])


def select_decision_threshold(forged_scores, labels):
    """Pick the forged probability threshold maximizing validation macro F1."""
    best_threshold = 0.5
    best_macro_f1 = -1.0
    for step in range(25, 76, 2):
        threshold = step / 100.0
        predicted = [1 if score >= threshold else 0 for score in forged_scores]
        matrix = [[0, 0], [0, 0]]
        for truth, guess in zip(labels, predicted):
            matrix[truth][guess] += 1
        f1s = []
        for idx in range(2):
            tp = matrix[idx][idx]
            fp = sum(matrix[r][idx] for r in range(2) if r != idx)
            fn = sum(matrix[idx][c] for c in range(2) if c != idx)
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            f1s.append(2 * p * r / max(p + r, 1e-12))
        macro_f1 = sum(f1s) / 2.0
        if macro_f1 > best_macro_f1 or (macro_f1 == best_macro_f1 and abs(threshold - 0.5) < abs(best_threshold - 0.5)):
            best_macro_f1 = macro_f1
            best_threshold = threshold
    return float(best_threshold)


@torch.inference_mode()
def collect_logits(model, loader, device):
    model.eval()
    logit_batches, label_batches, subgroups = [], [], []
    for images, labels, batch_subgroups in loader:
        images = images.to(device, non_blocking=True)
        logit_batches.append(model(images).detach().cpu())
        label_batches.append(labels.detach().cpu())
        subgroups.extend(batch_subgroups)
    return torch.cat(logit_batches), torch.cat(label_batches), subgroups


def metrics_from_logits(logits, labels, subgroups, temperature=1.0, decision_threshold=0.5):
    criterion = torch.nn.CrossEntropyLoss()
    scaled = logits / max(float(temperature), 1e-4)
    total_loss = float(criterion(scaled, labels))
    total = len(labels)
    scores = torch.softmax(scaled, dim=1)[:, 1]
    actual = labels.tolist()
    forged_scores = scores.tolist()
    predicted = scores.ge(float(decision_threshold)).long().tolist()

    matrix = [[0, 0], [0, 0]]  # rows: actual; columns: predicted; Genuine then Forged.
    for truth, guess in zip(actual, predicted):
        matrix[truth][guess] += 1
    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        tp = matrix[index][index]
        fp = sum(matrix[row][index] for row in range(2) if row != index)
        fn = sum(matrix[index][column] for column in range(2) if column != index)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        per_class[name] = {
            "support": sum(matrix[index]),
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        }

    subtype = {}
    for subgroup in ("copy_move", "splicing"):
        selected = [i for i, name in enumerate(subgroups) if name == subgroup]
        true_forged = sum(actual[i] == 1 for i in selected)
        detected_forged = sum(actual[i] == 1 and predicted[i] == 1 for i in selected)
        subtype[subgroup] = {
            "support": len(selected),
            "predicted_forged": sum(predicted[i] == 1 for i in selected),
            "forged_recall": detected_forged / max(true_forged, 1),
        }

    actual_tensor = torch.tensor(actual)
    score_tensor = torch.tensor(forged_scores)

    def score_distribution(selected):
        values = score_tensor[selected]
        if not len(values):
            return {"count": 0}
        quantiles = torch.quantile(values, torch.tensor([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]))
        return {
            "count": len(values),
            "min": float(quantiles[0]),
            "p10": float(quantiles[1]),
            "p25": float(quantiles[2]),
            "median": float(quantiles[3]),
            "p75": float(quantiles[4]),
            "p90": float(quantiles[5]),
            "max": float(quantiles[6]),
        }

    score_distributions = {
        "all": score_distribution(torch.ones(len(actual), dtype=torch.bool)),
        "actual_genuine": score_distribution(actual_tensor == 0),
        "actual_forged": score_distribution(actual_tensor == 1),
        "copy_move": score_distribution(torch.tensor([name == "copy_move" for name in subgroups])),
        "splicing": score_distribution(torch.tensor([name == "splicing" for name in subgroups])),
    }

    return {
        "count": total,
        "loss": total_loss,
        "accuracy": sum(a == p for a, p in zip(actual, predicted)) / max(total, 1),
        "precision_forged": per_class["forged"]["precision"],
        "recall_forged": per_class["forged"]["recall"],
        "f1_forged": per_class["forged"]["f1"],
        "macro_f1": sum(value["f1"] for value in per_class.values()) / len(per_class),
        "class_names": list(CLASS_NAMES),
        "confusion_matrix": matrix,
        "per_class": per_class,
        "forged_subgroup_metrics": subtype,
        "forged_score_distribution": score_distributions,
        "temperature": float(temperature),
        "decision_threshold": float(decision_threshold),
        "confidence_note": "Temperature-scaled softmax score." if temperature != 1.0 else "Softmax top-class score; not calibrated and not a guarantee of correctness.",
        "localization": "Not trained: CASIA 1.0 Gt ground-truth masks were unavailable.",
    }


@torch.inference_mode()
def evaluate_loader(model, loader, device, temperature=1.0, decision_threshold=0.5):
    logits, labels, subgroups = collect_logits(model, loader, device)
    return metrics_from_logits(
        logits,
        labels,
        subgroups,
        temperature=temperature,
        decision_threshold=decision_threshold,
    )


def class_weights(rows, split="train"):
    counts = Counter(row["label"] for row in rows if row["split"] == split)
    if any(counts[name] == 0 for name in CLASS_NAMES):
        raise ValueError(f"Both classes are required in the {split} split.")
    total = sum(counts.values())
    return torch.tensor([total / (len(CLASS_NAMES) * counts[name]) for name in CLASS_NAMES], dtype=torch.float32)
