"""Configuration, atomic checkpoints and reproducibility for adaptation."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def seed_everything(seed: int) -> None:
    """Set random seeds for full determinism."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# Checkpoint I/O


def save_checkpoint(path: str | Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write atomically to avoid leaving a truncated checkpoint on interruption.
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def get_device(requested: str | None = None, local_rank: int | None = None) -> torch.device:
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        if local_rank is not None:
            torch.cuda.set_device(local_rank)
            return torch.device(f"cuda:{local_rank}")
        return torch.device("cuda")
    return torch.device("cpu")


def storage_status(root, rounds):
    root = Path(root)
    return dict(
        resume_available=(root / "resume.pt").is_file(),
        checkpoint_rounds=[
            r for r in range(1, rounds + 1) if (root / "checkpoints" / f"r{r:02d}.pt").is_file()
        ],
    )


def completed_cleanup_plan(root):
    """List removable files after verifying the final round was committed."""
    root = Path(root)
    run = yaml.safe_load((root / "run.yaml").read_text(encoding="utf-8"))
    rounds = int(run["cycle"]["rounds"])
    stage = run["stage"]
    if stage["phase"] != "complete" or stage["round"] != rounds or stage["cache_state"] != rounds:
        raise ValueError("Only a completed cycle run with its final cache committed can be cleaned")
    for directory in ("checkpoints", "cache"):
        path = root / directory / f"r{rounds:02d}.pt"
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Final artifact is missing or empty; keeping training state: {path}")
    # Remove resume state last so earlier failures remain recoverable.
    candidates = [root / "checkpoints" / f"r{r:02d}.pt" for r in range(1, rounds)]
    candidates.append(root / "resume.pt")
    files = [p for p in candidates if p.is_file()]
    return run, files


def prune_completed_run(root):
    """Apply the final-only checkpoint policy to a completed run."""
    root = Path(root)
    run, files = completed_cleanup_plan(root)
    removed_bytes = sum(p.stat().st_size for p in files)
    for path in files:
        path.unlink()
    run["storage"] = storage_status(root, int(run["cycle"]["rounds"]))
    temporary = root / "run.yaml.tmp"
    temporary.write_text(yaml.safe_dump(run, allow_unicode=True, sort_keys=False), encoding="utf-8")
    temporary.replace(root / "run.yaml")
    return [str(p.relative_to(root)) for p in files], removed_bytes
