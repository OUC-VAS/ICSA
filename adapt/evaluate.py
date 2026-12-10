#!/usr/bin/env python3
"""Evaluate adapted student weights or recompute metrics from cached predictions."""
import argparse
from pathlib import Path

import torch
import yaml

from train_source.experiment import read_yaml

from .cycle_engine import predict
from .cycle_prior import score_prototypes, shared_scores
from .data import build_eval_loader
from .model_bridge import build_msfda_model
from .reporting import METRIC_FIELDS, append_rows, evaluation_rows
from .runtime import get_device, seed_everything


def _load_default_run(config_path: str, manifest: str) -> dict:
    settings = read_yaml(config_path)
    detector = settings["detector"]
    adapt = settings["adapt"]
    return dict(
        seed=adapt["runtime"]["seed"],
        num_workers=adapt["runtime"]["num_workers"],
        eval_manifest=manifest,
        view=dict(
            image_size=settings["train_source"]["resolution"],
            frame_num=adapt["target_adaptation"]["frame_num"],
            use_face_crop=True,
            mean=detector.get("mean", [0.5] * 3),
            std=detector.get("std", [0.5] * 3),
        ),
        cycle=dict(
            rounds=adapt["cycle"]["rounds"],
            weight_temperature=adapt["cycle"]["weight_temperature"],
        ),
        config={**detector, **adapt},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir", help="Run directory containing run.yaml and checkpoints/")
    group.add_argument("--checkpoint", help="Standalone adapted checkpoint (e.g., r03.pt)")
    parser.add_argument("--state", type=int, help="Round to evaluate (default: final round)")
    parser.add_argument(
        "--cached", action="store_true", help="Use saved predictions, including round zero"
    )
    parser.add_argument("--manifest", help="Evaluation manifest (required with --checkpoint)")
    parser.add_argument(
        "--config",
        default="configs/xception.yaml",
        help="Shared settings YAML used with standalone --checkpoint",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", help="Optional output CSV; metrics are printed by default")
    args = parser.parse_args()

    if args.cached and args.checkpoint:
        parser.error("--cached requires --run-dir with cache/rXX.pt")
    if args.cached and args.manifest:
        parser.error(
            "--cached uses the original evaluation samples; it cannot evaluate another --manifest"
        )
    if args.checkpoint and not args.manifest:
        parser.error("--manifest is required when evaluating a standalone --checkpoint")

    cache = None
    if args.run_dir:
        root = Path(args.run_dir)
        run = yaml.safe_load((root / "run.yaml").read_text(encoding="utf-8"))
        state_index = run["cycle"]["rounds"] if args.state is None else args.state
        checkpoint_path = root / "checkpoints" / f"r{state_index:02d}.pt"
        cache_path = root / "cache" / f"r{state_index:02d}.pt"
        if args.cached:
            if not cache_path.is_file():
                parser.error(f"{cache_path} not found; omit --cached to run model inference.")
            cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        else:
            if not checkpoint_path.is_file():
                parser.error(
                    f"{checkpoint_path} is not retained. Use --cached for saved predictions; "
                    "only retained model weights can evaluate new images."
                )
            if cache_path.is_file():
                cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.is_file():
            parser.error(f"Checkpoint not found: {checkpoint_path}")
        run = _load_default_run(args.config, args.manifest)
        state_index = run["cycle"]["rounds"] if args.state is None else args.state

    cfg, view = run["config"], run["view"]
    if not args.cached:
        seed_everything(run["seed"])
        backend = run.get("backend")
        if backend:
            torch.backends.cuda.matmul.allow_tf32 = backend["cuda_matmul_tf32"]
            torch.backends.cudnn.allow_tf32 = backend["cudnn_tf32"]
            torch.backends.cudnn.deterministic = backend["cudnn_deterministic"]
            torch.backends.cudnn.benchmark = backend["cudnn_benchmark"]
            torch.set_float32_matmul_precision(backend["float32_matmul_precision"])
        device = get_device(args.device)

    loader = build_eval_loader(
        args.manifest or run["eval_manifest"],
        batch_size=cfg["target_adaptation"]["batch_size"],
        image_size=view["image_size"],
        num_workers=run["num_workers"],
        use_face_crop=view["use_face_crop"],
        frame_num=view["frame_num"],
        mean=view.get("mean", [0.5] * 3),
        std=view.get("std", [0.5] * 3),
    )

    if args.cached:
        scored = cache["eval"]
        ids = torch.tensor(loader.dataset.df.sample_index.astype(int).tolist())
        if not torch.equal(scored["sample_index"], ids):
            raise ValueError("Cached predictions do not match the current evaluation sample order")
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if args.state is None and "round" in checkpoint:
            state_index = int(checkpoint["round"])
        probabilities, features = [], []
        for state in checkpoint["students"]:
            model = build_msfda_model(
                cfg, device=torch.device("cpu"), load_pretrained=False
            ).float()
            model.load_state_dict(state)
            p, z, _ = predict(model, loader, device)
            probabilities.append(p)
            features.append(z)
            del model
        stacked_p = torch.stack(probabilities, 1)
        stacked_z = torch.stack(features, 1)
        if cache is not None and "prototypes" in cache:
            centers = cache["prototypes"]["score"]
            valid = cache["prototypes"]["score_valid"]
        else:
            centers, valid, _ = score_prototypes(stacked_z, stacked_p)
        scored = shared_scores(
            stacked_p,
            stacked_z,
            centers,
            valid,
            run["cycle"]["weight_temperature"],
        )

    rows = evaluation_rows(state_index, scored, loader.dataset.df)
    if args.output:
        # Write a fresh CSV for this evaluation.
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.unlink(missing_ok=True)
        append_rows(output, METRIC_FIELDS, rows)
    for row in rows:
        if row["metric"] in {"auc", "bacc", "brier"}:
            print(f"{row['object']:16s} {row['level']:5s} {row['metric']:6s} {row['value']:.6f}")


if __name__ == "__main__":
    main()
