"""Training losses, validation metrics, and confidence calibration."""

import torch
from torch.nn import functional as F

from .network import CLASS_NAMES


def multitask_loss(outputs, labels, masks, class_weights=None):
    classification_loss = F.cross_entropy(
        outputs["class_logits"],
        labels,
        weight=class_weights,
        label_smoothing=0.05,
    )
    mask_logits = outputs["mask_logits"]
    bce = F.binary_cross_entropy_with_logits(mask_logits, masks)
    probabilities = torch.sigmoid(mask_logits)
    dimensions = (1, 2, 3)
    intersection = (probabilities * masks).sum(dimensions)
    denominator = probabilities.sum(dimensions) + masks.sum(dimensions)
    dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))
    return classification_loss + 0.6 * (bce + dice_loss.mean())


def _classification_metrics(logits, targets, temperature=1.0):
    probabilities = torch.softmax(logits / max(float(temperature), 1e-4), dim=1)
    confidence, predictions = probabilities.max(dim=1)
    confusion = torch.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=torch.long)
    for actual, predicted in zip(targets.tolist(), predictions.tolist()):
        confusion[actual, predicted] += 1
    f1_scores = []
    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        true_positive = int(confusion[index, index])
        false_positive = int(confusion[:, index].sum()) - true_positive
        false_negative = int(confusion[index, :].sum()) - true_positive
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        f1_scores.append(f1)
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1}
    one_hot = F.one_hot(targets, num_classes=len(CLASS_NAMES)).float()
    brier_score = float(((probabilities - one_hot) ** 2).sum(dim=1).mean())
    calibration_error = 0.0
    for lower in torch.linspace(0, 0.9, 10):
        upper = lower + 0.1
        selected = (confidence >= lower) & (confidence < upper if upper < 1 else confidence <= upper)
        if selected.any():
            calibration_error += float(selected.float().mean()) * abs(
                float((predictions[selected] == targets[selected]).float().mean())
                - float(confidence[selected].mean())
            )
    return {
        "accuracy": float((predictions == targets).float().mean()),
        "macro_f1": sum(f1_scores) / len(f1_scores),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "calibration": {"expected_calibration_error": calibration_error, "brier_score": brier_score},
        "logits": logits,
        "targets": targets,
    }


def choose_confidence_thresholds(logits, targets, temperature, minimum_precision=0.90):
    """Pick per-predicted-class cutoffs on validation data; impossible targets abstain."""
    probabilities = torch.softmax(logits / max(float(temperature), 1e-4), dim=1)
    confidence, predictions = probabilities.max(dim=1)
    correct = predictions.eq(targets)
    cutoffs = {}
    for class_index, class_name in enumerate(CLASS_NAMES):
        predicted_as_class = predictions.eq(class_index)
        class_confidence = confidence[predicted_as_class]
        class_correct = correct[predicted_as_class]
        selected_cutoff = 1.01
        if class_confidence.numel():
            for cutoff in torch.unique(class_confidence, sorted=True):
                accepted = class_confidence >= cutoff
                precision = float(class_correct[accepted].float().mean())
                if precision >= minimum_precision:
                    selected_cutoff = float(cutoff)
                    break
        cutoffs[class_name] = selected_cutoff
    return cutoffs


def selective_metrics(logits, targets, temperature, confidence_thresholds):
    probabilities = torch.softmax(logits / max(float(temperature), 1e-4), dim=1)
    confidence, predictions = probabilities.max(dim=1)
    thresholds = torch.tensor(
        [confidence_thresholds[name] for name in CLASS_NAMES], dtype=confidence.dtype
    )[predictions]
    accepted = confidence >= thresholds
    count = int(accepted.sum())
    return {
        "coverage": count / max(len(targets), 1),
        "accepted_count": count,
        "total_count": int(len(targets)),
        "accepted_accuracy": float(predictions[accepted].eq(targets[accepted]).float().mean()) if count else None,
        "class_thresholds": confidence_thresholds,
    }


def _localization_counts(mask_logits, masks, thresholds):
    probabilities = torch.sigmoid(mask_logits)
    forged_images = masks.flatten(1).sum(dim=1) > 0
    counts = {}
    for threshold in thresholds:
        predicted = (probabilities >= threshold) & forged_images[:, None, None, None]
        actual = (masks >= 0.5) & forged_images[:, None, None, None]
        tp = int((predicted & actual).sum())
        fp = int((predicted & ~actual).sum())
        fn = int((~predicted & actual).sum())
        counts[float(threshold)] = (tp, fp, fn)
    return counts


def _mask_scores(counts):
    scores = {}
    for threshold, (tp, fp, fn) in counts.items():
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        iou = tp / max(tp + fp + fn, 1)
        scores[threshold] = {"precision": precision, "recall": recall, "f1": f1, "iou": iou}
    return scores


@torch.no_grad()
def evaluate(model, loader, device, thresholds=None, temperature=1.0):
    thresholds = thresholds or [0.5]
    model.eval()
    logits_batches = []
    target_batches = []
    mask_counts = {float(threshold): (0, 0, 0) for threshold in thresholds}
    for images, labels, masks in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        outputs = model(images)
        logits_batches.append(outputs["class_logits"].detach().cpu())
        target_batches.append(labels.detach().cpu())
        batch_counts = _localization_counts(outputs["mask_logits"].detach(), masks, thresholds)
        for threshold, values in batch_counts.items():
            mask_counts[threshold] = tuple(left + right for left, right in zip(mask_counts[threshold], values))
    logits = torch.cat(logits_batches)
    targets = torch.cat(target_batches)
    classification = _classification_metrics(logits, targets, temperature=temperature)
    classification["localization"] = _mask_scores(mask_counts)
    return classification


def fit_temperature(logits, targets):
    """Grid-search a scalar temperature on validation logits only."""
    candidates = torch.linspace(0.5, 5.0, 91)
    losses = [float(F.cross_entropy(logits / value, targets)) for value in candidates]
    return float(candidates[min(range(len(losses)), key=losses.__getitem__)])


def choose_mask_threshold(validation_metrics):
    return max(
        validation_metrics["localization"],
        key=lambda threshold: validation_metrics["localization"][threshold]["f1"],
    )
