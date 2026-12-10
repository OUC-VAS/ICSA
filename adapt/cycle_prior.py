"""Reliability-weighted fusion, external teacher targets and distillation losses."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

EPS = 1e-6


def require_finite(name, *values):
    """Reject nonfinite scores before they enter the prediction cache."""
    if any(not torch.isfinite(value).all() for value in values):
        raise FloatingPointError(f"Nonfinite {name}")


@torch.no_grad()
def soft_centers(features, probabilities):
    require_finite("prototype inputs", features, probabilities)
    features = F.normalize(features.float(), dim=-1)
    weights = probabilities.float()
    mass = weights.sum(0)
    means = (weights.T @ features) / mass.clamp_min(EPS).unsqueeze(-1)
    norms = means.norm(dim=-1)
    valid = (mass > EPS) & (norms > EPS)
    centers = F.normalize(means, dim=-1)
    return centers, valid, {"mass": mass, "mean_norm": norms}


@torch.no_grad()
def score_prototypes(features, probabilities):
    centers, valid, stats = [], [], []
    for expert in range(probabilities.shape[1]):
        center, supported, detail = soft_centers(features[:, expert], probabilities[:, expert])
        distance = (center[0] - center[1]).norm()
        informative = bool(supported.all() and distance > EPS)
        reason = "ok"
        if not supported.all():
            reason = "insufficient_soft_mass_or_center_norm"
        elif distance <= EPS:
            reason = "coincident_centers"
        centers.append(center)
        valid.append(informative)
        stats.append({**detail, "reason": reason, "distance": distance})
    return torch.stack(centers), torch.tensor(valid), stats


@torch.no_grad()
def fuse_reliability(probabilities, consensus, alignment, temperature=0.20):
    """Combine consensus and prototype alignment to weight the five predictions."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    require_finite("fusion inputs", probabilities, consensus, alignment)
    if probabilities.ndim != 3 or probabilities.shape[-1] != 2:
        raise ValueError("probabilities must have shape [samples, experts, 2]")
    if consensus.shape != probabilities.shape[:2] or alignment.shape != consensus.shape:
        raise ValueError("C and A must match [samples, experts]")
    reliability = consensus + alignment
    weights = (reliability / temperature).softmax(1)
    return {
        "p": probabilities,
        "C": consensus,
        "A": alignment,
        "R": reliability,
        "w": weights,
        "q_all": (weights.unsqueeze(-1) * probabilities).sum(1),
    }


@torch.no_grad()
def shared_scores(probabilities, features, centers, valid, temperature=0.20):
    require_finite("expert predictions", probabilities, features)
    probabilities = probabilities.float()
    features = F.normalize(features.float(), dim=-1)
    expert_count = probabilities.shape[1]
    reference = (probabilities.sum(1, keepdim=True) - probabilities) / (expert_count - 1)
    midpoint = (probabilities + reference) / 2
    log_midpoint = midpoint.clamp_min(1e-12).log()
    js = 0.5 * (
        (probabilities * (probabilities.clamp_min(1e-12).log() - log_midpoint)).sum(-1)
        + (reference * (reference.clamp_min(1e-12).log() - log_midpoint)).sum(-1)
    )
    consensus = 1 - js / math.log(2)
    similarities = torch.einsum("ned,ecd->nec", features, centers)
    predicted = probabilities.argmax(-1, keepdim=True)
    own = similarities.gather(-1, predicted).squeeze(-1)
    other = similarities.gather(-1, 1 - predicted).squeeze(-1)
    alignment = torch.sigmoid(2 * (own - other))
    alignment[:, ~valid] = 0.5
    return fuse_reliability(probabilities, consensus, alignment, temperature)


@torch.no_grad()
def external_targets(scored, temperature=0.20, strict_consensus=False):
    """For each student, fuse the other experts' current predictions using their reliability."""
    probabilities, reliability = scored["p"], scored["R"]
    targets = []
    for student in range(probabilities.shape[1]):
        scores = reliability.clone()
        if strict_consensus:
            others = [e for e in range(probabilities.shape[1]) if e != student]
            external = probabilities[:, others]
            reference = (external.sum(1, keepdim=True) - external) / (len(others) - 1)
            mid = (external + reference) / 2
            js = 0.5 * (
                (external * (external.clamp_min(1e-12).log() - mid.clamp_min(1e-12).log())).sum(-1)
                + (reference * (reference.clamp_min(1e-12).log() - mid.clamp_min(1e-12).log())).sum(
                    -1
                )
            )
            scores[:, others] = (1 - js / math.log(2)) + scored["A"][:, others]
        scores[:, student] = -torch.inf
        weights = (scores / temperature).softmax(1)
        targets.append((weights.unsqueeze(-1) * probabilities).sum(1))
    return torch.stack(targets, 1)


def cycle_losses(
    student_output,
    fixed,
    self_target,
    external,
    student_temp=0.10,
    *,
    multi_enabled=True,
    self_enabled=True,
):
    # The self-distillation branch uses the configured weak or strong view.
    # KD-only updates do not construct a self target.
    reference = student_output if student_output is not None else fixed
    zero = reference.logits.new_zeros(()) if reference is not None else torch.tensor(0.0)
    self_loss = zero
    if self_enabled:
        self_loss = (
            -(self_target * F.log_softmax(student_output.logits / student_temp, dim=-1))
            .sum(-1)
            .mean()
        )
    multi_loss = zero
    if multi_enabled:
        multi_loss = F.kl_div(F.log_softmax(fixed.logits, dim=-1), external, reduction="batchmean")
    return {"self": self_loss, "multi": multi_loss}
