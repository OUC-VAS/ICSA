#!/usr/bin/env python3
"""Summarize a fixed round across completed runs and paired seeds."""
import argparse
from pathlib import Path

import pandas as pd
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Run directories for the selected seeds")
    parser.add_argument("--state", default="r03")
    args = parser.parse_args()
    frames = []
    target_settings = {}
    for directory in args.runs:
        root = Path(directory)
        run = yaml.safe_load((root / "run.yaml").read_text())
        if run["stage"]["phase"] != "complete":
            raise ValueError(f"Incomplete run: {root}")
        settings = {
            key: run[key] for key in ("cycle", "view", "backend", "num_workers", "train_manifest")
        }
        settings["batch_size"] = run["config"]["target_adaptation"]["batch_size"]
        target = run["eval_manifest"]
        if target in target_settings and target_settings[target] != settings:
            raise ValueError(f"Cannot pool different training settings for the same target: {root}")
        target_settings[target] = settings
        frame = pd.read_csv(root / "metrics.csv")
        frame = frame[
            (frame.state == args.state)
            & (frame.split == "eval")
            & frame.level.isin(["frame", "video"])
        ].copy()
        frame["seed"] = run["seed"]
        frame["manifest"] = run["eval_manifest"]
        frame["run"] = str(root)
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    keys = ["manifest", "object", "level", "metric"]
    if combined.duplicated(keys + ["seed"]).any():
        raise ValueError(
            "A target has multiple runs with the same seed; pass one predeclared run per seed"
        )
    summary = combined.groupby(keys).value.agg(["mean", "std", "count"])
    print(summary.to_csv())  # Pandas reports the sample standard deviation and seed count.


if __name__ == "__main__":
    main()
