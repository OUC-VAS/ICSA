"""Xception detector construction, feature extraction and source weight loading."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_source.model import MsfdaXceptionDetector

logger = logging.getLogger(__name__)


@dataclass
class ModelOutput:
    """MSFDA-compatible model output."""

    logits: torch.Tensor  # [B, 2]
    probs: torch.Tensor  # [B, 2]
    features: torch.Tensor  # [B, proj_dim] L2-normalized


class MSFDADetector(nn.Module):
    """Expose the source detector's logits, probabilities and normalized features."""

    def __init__(self, detector: nn.Module):
        super().__init__()
        self.detector = detector

    def forward(self, x: torch.Tensor) -> ModelOutput:
        """x: [B, 3, H, W] tensor."""
        out = self.detector({"image": x})
        logits = out["cls"]  # [B, 2]
        probs = F.softmax(logits, dim=1)  # [B, 2]
        features = out["feat"]  # [B, proj_dim] (already L2-normed)
        return ModelOutput(logits=logits, probs=probs, features=features)

    @torch.no_grad()
    def inference(self, data_dict: Dict) -> ModelOutput:
        """Inference accepting DF40 data_dict."""
        return self(data_dict["image"])

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


def build_msfda_model(
    config: Dict,
    device: Optional[torch.device] = None,
    load_pretrained: bool = True,
) -> MSFDADetector:
    """Wrap the source detector while preserving its checkpoint parameter names."""
    detector = MsfdaXceptionDetector({**config, "load_pretrained": load_pretrained})
    model = MSFDADetector(detector)

    if device is not None:
        model.to(device)

    return model


def resolve_latest_expert_ckpt(ckpt_path: str) -> str:
    """Return an existing checkpoint path, or fall back to the latest timestamped checkpoint."""
    p = Path(ckpt_path)
    if p.is_file():
        return str(p.resolve())
    if p.name == "ckpt_best.pth" and len(p.parts) >= 3:
        root = p.parents[1]
        dataset_key = p.parent.name if p.parent.name.endswith("_ff") else f"{p.parent.name}_ff"
        candidates = list(root.glob(f"*/test/{dataset_key}/ckpt_best.pth"))
        if candidates:
            return str(max(candidates, key=lambda c: c.stat().st_mtime).resolve())
    raise FileNotFoundError(f"Source checkpoint not found: {ckpt_path}")


def load_source_ckpt(
    model: MSFDADetector,
    ckpt_path: str,
    map_location: str = "cpu",
) -> int:
    """Load all backbone, neck and head tensors from a source checkpoint."""
    raw = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    sd = raw.get("model", raw.get("state_dict", raw))

    if not isinstance(sd, dict):
        raise ValueError(f"Unexpected checkpoint format in {ckpt_path}: {type(sd)}")

    # Strip DDP 'module.' prefix if present
    sd = {k.removeprefix("module."): v for k, v in sd.items()}

    # Strip 'detector.' prefix if the checkpoint was saved from an MSFDADetector wrapper.
    # The inner detector (MsfdaXceptionDetector) expects bare keys (backbone.xxx).
    if sd and all(k.startswith("detector.") for k in sd):
        sd = {k[len("detector.") :]: v for k, v in sd.items()}

    model.detector.load_state_dict(sd, strict=True)
    loaded = len(sd)
    logger.info(f"Loaded {loaded} parameter/buffer tensors from {ckpt_path}")
    return loaded
