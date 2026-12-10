"""Round-level evaluation metrics and training diagnostics."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

METRIC_FIELDS = ["state", "split", "object", "level", "metric", "value", "n", "reason"]
TRAIN_FIELDS = [
    "round",
    "student_id",
    "epoch",
    "step",
    "row_type",
    "sampler_seed",
    "n",
    "batches",
    "seconds",
    "self_raw",
    "multi_raw",
    "self_weighted",
    "multi_weighted",
    "total",
    "grad_norm",
    "clip_ratio",
    "ema_fake_probability",
    "ema_fake_argmax",
    "centered_fake_probability",
    "centered_fake_argmax",
    "center_norm",
    "grad_self",
    "grad_multi",
    "cos_self_multi",
]


def safe_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute ROC-AUC safely; returns NaN when only one class is present."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def binary_metrics(
    y_true: List[int],
    y_score: List[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute ACC, bACC, F1, AUC from raw scores."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.size == 0:
        return {
            "acc": float("nan"),
            "bacc": float("nan"),
            "f1": float("nan"),
            "auc": float("nan"),
        }
    y_pred = (y_score >= threshold).astype(np.int64)
    # Compute all metrics with an explicit label set so that degenerate
    # single-class batches (common when the eval set is highly imbalanced or
    # a video bucket mixes classes) do not trigger sklearn UserWarnings such as
    # "A single label was found in 'y_true' and 'y_pred'" or
    # "y_pred contains classes not in y_true".
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bacc": float(0.5 * (tpr + tnr)),
        "f1": float(
            f1_score(y_true, y_pred, labels=[0, 1], pos_label=1, average="binary", zero_division=0)
        ),
        "auc": safe_auc(y_true, y_score),
    }


def aggregate_video_scores(
    video_ids: Sequence[str],
    y_true: Sequence[int],
    y_score: Sequence[float],
    reduction: str = "mean",
):
    """
    Aggregate frame-level scores into video-level scores.

    Args:
        video_ids: Per-frame video identifiers.
        y_true: Per-frame ground-truth labels.
        y_score: Per-frame prediction scores.
        reduction: Aggregation method — 'mean', 'max', or 'median'.

    Returns:
        (out_vid, out_true, out_score) — per-video lists.
    """
    buckets: Dict[str, Dict] = {}
    for vid, label, score in zip(video_ids, y_true, y_score):
        vid = str(vid)
        if vid not in buckets:
            buckets[vid] = {"label": int(label), "scores": []}
        buckets[vid]["scores"].append(float(score))

    out_vid, out_true, out_score = [], [], []
    for vid, item in sorted(buckets.items()):
        scores = np.asarray(item["scores"], dtype=np.float32)
        if reduction == "max":
            reduced = float(scores.max())
        elif reduction == "median":
            reduced = float(np.median(scores))
        else:
            reduced = float(scores.mean())
        out_vid.append(vid)
        out_true.append(int(item["label"]))
        out_score.append(reduced)

    return out_vid, out_true, out_score


def append_rows(path, fields, rows):
    path = Path(path)
    exists = path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def truncate_csv(path, committed_rows, fields=None):
    """Discard CSV rows after the last committed resume boundary."""
    path = Path(path)
    if not path.exists():
        return
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = fields or reader.fieldnames
        rows = list(reader)[:committed_rows]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def csv_count(path):
    if not Path(path).exists():
        return 0
    with Path(path).open(newline="") as stream:
        return max(sum(1 for _ in csv.reader(stream)) - 1, 0)


def metric_row(state, split, obj, level, metric, value, n, reason=""):
    return dict(
        state=f"r{state:02d}",
        split=split,
        object=obj,
        level=level,
        metric=metric,
        value=float(value),
        n=int(n),
        reason=reason,
    )


def prediction_diagnostics(state, split, scored):
    rows = []
    p, w = scored["p"], scored["w"]
    objects = {f"expert_{e}": p[:, e] for e in range(p.shape[1])}
    objects.update(soft=scored["q_all"], uniform=p.mean(1))
    for name, prob in objects.items():
        for key, value in {
            "fake_probability": prob[:, 1].mean(),
            "fake_argmax_ratio": prob.argmax(-1).float().mean(),
            "prediction_entropy": -(prob * prob.clamp_min(1e-12).log()).sum(-1).mean(),
        }.items():
            rows.append(metric_row(state, split, name, "diagnostic", key, value, len(p)))
    for e in range(p.shape[1]):
        rows.append(
            metric_row(
                state, split, f"expert_{e}", "diagnostic", "mean_weight", w[:, e].mean(), len(p)
            )
        )
        for h in range(e):
            disagreement = (p[:, e].argmax(-1) != p[:, h].argmax(-1)).float().mean()
            rows.append(
                metric_row(
                    state,
                    split,
                    f"expert_{h}_{e}",
                    "diagnostic",
                    "disagreement",
                    disagreement,
                    len(p),
                )
            )
    rows.append(
        metric_row(
            state,
            split,
            "soft",
            "diagnostic",
            "weight_entropy",
            -(w * w.clamp_min(1e-12).log()).sum(-1).mean(),
            len(p),
        )
    )
    return rows


def evaluation_rows(state, scored, dataframe):
    # Evaluation labels are read only for reporting.
    labels = dataframe.label.astype(int).to_numpy()
    video_ids = dataframe.video_id.astype(str).tolist()
    grouped = dataframe.groupby("video_id").label.nunique()
    if (grouped > 1).any():
        raise ValueError("A video_id has inconsistent evaluation labels")
    p = scored["p"]
    objects = {f"expert_{e}": p[:, e, 1].numpy() for e in range(p.shape[1])}
    objects.update(soft=scored["q_all"][:, 1].numpy(), uniform=p.mean(1)[:, 1].numpy())
    # Report top-four fusion alongside the five-expert ensemble.
    weights = scored["w"].clone()
    weights.scatter_(1, weights.argmin(1, keepdim=True), 0)
    weights /= weights.sum(1, keepdim=True)
    objects["top4_diagnostic"] = (weights * p[:, :, 1]).sum(1).numpy()
    rows = []
    for name, scores in objects.items():
        _, video_labels, video_scores = aggregate_video_scores(video_ids, labels, scores)
        for level, y, score in [("frame", labels, scores), ("video", video_labels, video_scores)]:
            y, score = np.asarray(y), np.asarray(score)
            metrics = binary_metrics(y.tolist(), score.tolist())
            tn, fp, fn, tp = confusion_matrix(y, score >= 0.5, labels=[0, 1]).ravel()
            metrics.update(
                brier=np.mean((score - y) ** 2),
                real_count=(y == 0).sum(),
                fake_count=(y == 1).sum(),
                tn=tn,
                fp=fp,
                fn=fn,
                tp=tp,
            )
            for key, value in metrics.items():
                reason = "single_class" if key == "auc" and math.isnan(value) else ""
                rows.append(metric_row(state, "eval", name, level, key, value, len(y), reason))
    return rows


def prototype_rows(state, centers, valid, stats, previous=None):
    rows = []
    for e, center in enumerate(centers):
        cosine = float((center[0] * center[1]).sum()) if valid[e] else float("nan")
        values = {
            "valid": valid[e],
            "class_cosine": cosine,
            "class_angle_deg": (
                math.degrees(math.acos(max(-1, min(1, cosine)))) if valid[e] else float("nan")
            ),
        }
        for c in range(2):
            values[f"class_{c}_mass"] = stats[e]["mass"][c]
            if previous is not None:
                values[f"class_{c}_previous_cosine"] = (
                    (center[c] * previous["score"][e, c]).sum()
                    if valid[e] and previous["score_valid"][e]
                    else float("nan")
                )
        for key, value in values.items():
            rows.append(
                metric_row(
                    state, "train", f"score_{e}", "prototype", key, value, 2, stats[e]["reason"]
                )
            )
    return rows


def gradient_diagnostics(weighted_losses, parameters):
    """Measure gradients on the existing graph without updating parameters or teachers."""
    gradients = {}
    for name, loss in weighted_losses.items():
        gradients[name] = (
            torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
            if loss.requires_grad
            else (None,) * len(parameters)
        )
    result, norms = {}, {}
    for name, values in gradients.items():
        norm_squared = sum(
            (g.detach().square().sum() for g in values if g is not None),
            torch.tensor(0.0, device=parameters[0].device),
        )
        norms[name] = norm_squared.sqrt()
        result[f"grad_{name}"] = float(norms[name])
    denominator = norms["self"] * norms["multi"]
    cosine = float("nan")
    if denominator != 0:
        dot = sum(
            (a.detach() * b.detach()).sum()
            for a, b in zip(gradients["self"], gradients["multi"])
            if a is not None and b is not None
        )
        cosine = float(dot / denominator)
    result["cos_self_multi"] = cosine
    return result
