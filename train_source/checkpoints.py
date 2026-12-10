"""Completion records for independent source training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def completion_path(checkpoint: str | Path) -> Path:
    return Path(str(checkpoint) + ".complete.json")


def begin_source_training(checkpoint: str | Path) -> None:
    # A forced/restarted run must invalidate an earlier success before doing work.
    completion_path(checkpoint).unlink(missing_ok=True)


def finish_source_training(
    checkpoint, *, method, completed_epochs, expected_epochs, best_epoch, phase=1, protocol=None
):
    if completed_epochs != expected_epochs or completed_epochs <= 0 or best_epoch is None:
        raise ValueError("Cannot mark incomplete source training as complete")
    checkpoint = Path(checkpoint)
    record = dict(
        method=method,
        completed_epochs=completed_epochs,
        expected_epochs=expected_epochs,
        best_epoch=best_epoch,
        phase=phase,
        protocol=protocol or {},
        checkpoint_sha256=file_sha256(checkpoint),
    )
    path = completion_path(checkpoint)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def require_complete_source(
    checkpoint, method, *, expected_epochs=None, phase=1, expected_seed=None
):
    path = completion_path(checkpoint)
    if not path.is_file():
        raise ValueError(f"Source training completion record missing: {path}; retrain this source")
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        record.get("method") != method
        or record.get("phase") != phase
        or record.get("completed_epochs", 0) <= 0
        or record.get("completed_epochs") != record.get("expected_epochs")
        or (expected_epochs is not None and record["completed_epochs"] != expected_epochs)
        or record.get("checkpoint_sha256") != file_sha256(checkpoint)
    ):
        raise ValueError(
            f"Source completion record does not match checkpoint/protocol: {checkpoint}"
        )
    if expected_seed is not None and record["protocol"].get("manualSeed") != expected_seed:
        raise ValueError(f"Source seed does not match requested seed {expected_seed}: {checkpoint}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--phase", default=1, type=int)
    parser.add_argument("--seed", type=int, help="Expected source training seed")
    args = parser.parse_args()
    try:
        require_complete_source(
            args.checkpoint,
            args.method,
            expected_epochs=args.epochs,
            phase=args.phase,
            expected_seed=args.seed,
        )
    except (ValueError, OSError) as error:
        print(error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
