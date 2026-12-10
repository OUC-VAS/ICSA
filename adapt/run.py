"""Initialize source experts and data loaders and record the run settings."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch

from train_source.augmentation import COMPATIBILITY_ID
from train_source.experiment import read_yaml

from .cycle_engine import CycleTrainer
from .data import build_cycle_dataset, build_cycle_loader, build_eval_loader
from .model_bridge import build_msfda_model, load_source_ckpt, resolve_latest_expert_ckpt
from .runtime import get_device, seed_everything


def git_output(*args):
    root = Path(__file__).resolve().parents[1]
    # Only query git when this directory is itself a Git repository.
    if not (root / ".git").exists():
        return "unavailable"
    try:
        result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    except FileNotFoundError:
        return "unavailable"
    return result.stdout if result.returncode == 0 else "unavailable"


def run_cycle(args, cfg, device):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("MSFDA adaptation currently uses a single device")
    if cfg["runtime"]["amp"]:
        raise ValueError("MSFDA adaptation uses FP32; disable runtime.amp")
    if args.image_size != 256:
        raise ValueError("MSFDA adaptation uses 256-pixel views")
    if args.rounds is not None:
        cfg.setdefault("cycle", {})["rounds"] = args.rounds
    # Keep each source checkpoint paired with its training record.
    paths = [resolve_latest_expert_ckpt(path) for path in args.expert_ckpts]
    sources = []
    for path in paths:
        record_path = Path(path + ".complete.json")
        if record_path.exists():
            raw_record = json.loads(record_path.read_text())
            record = {
                k: raw_record[k]
                for k in (
                    "method",
                    "completed_epochs",
                    "expected_epochs",
                    "best_epoch",
                    "checkpoint_sha256",
                )
                if k in raw_record
            }
        else:
            record = None
        sources.append(dict(path=path, existing_source_record=record))
    # Apply source normalization to all training and evaluation views.
    mean, std = cfg.get("mean", [0.5] * 3), cfg.get("std", [0.5] * 3)
    common = dict(
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        use_face_crop=args.use_face_crop,
        frame_num=cfg["target_adaptation"]["frame_num"],
        mean=mean,
        std=std,
    )
    fixed_loader = build_eval_loader(args.train_manifest, **common)
    fixed_loader.dataset.include_labels = False
    eval_loader = build_eval_loader(args.eval_manifest, **common)
    train_dataset = build_cycle_dataset(fixed_loader.dataset, args.image_size, mean=mean, std=std)

    def train_loader_factory(seed):
        return build_cycle_loader(train_dataset, args.batch_size, args.num_workers, seed)

    students = []
    for path in paths:
        model = build_msfda_model(cfg, device=torch.device("cpu"), load_pretrained=False)
        load_source_ckpt(model, path)
        students.append(model)
    backend = dict(
        cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
    )
    # Preserve code provenance alongside the ordered expert checkpoints.
    code_paths = [
        "adapt",
        "train_source",
        args.config,
        *args.config_inputs,
        "run_icsa_adapt_within_category.sh",
        "run_icsa_adapt_within_category_all.sh",
        "run_icsa_adapt_cross_category.sh",
    ]
    metadata = dict(
        command=sys.argv,
        commit=git_output("rev-parse", "HEAD").strip(),
        working_diff=git_output("diff", "HEAD", "--", *code_paths),
        untracked_code={
            path: Path(path).read_text()
            for path in git_output(
                "ls-files", "--others", "--exclude-standard", "--", *code_paths
            ).splitlines()
            if Path(path).suffix in {".py", ".yaml", ".sh"}
        },
        experts=paths,
        source_records=sources,
        train_manifest=args.train_manifest,
        eval_manifest=args.eval_manifest,
        view=dict(
            image_size=args.image_size,
            resize="PIL bilinear",
            mean=mean,
            std=std,
            fixed_flip=False,
            use_face_crop=args.use_face_crop,
            strong="DF40 Albumentations",
            frame_num=common["frame_num"],
        ),
        dependencies={
            package: version(package)
            for package in (
                "torch",
                "torchvision",
                "numpy",
                "pandas",
                "albumentations",
                "Pillow",
                "scikit-learn",
            )
        },
        dependency_compatibility={"imgaug_numpy2": COMPATIBILITY_ID},
        hardware=dict(
            platform=platform.platform(),
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        ),
        backend=backend,
        num_workers=args.num_workers,
    )
    CycleTrainer(
        students,
        fixed_loader,
        eval_loader,
        train_loader_factory,
        cfg,
        args.output_dir,
        device,
        metadata,
    ).fit(resume=args.resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=["cycle"], default="cycle")
    parser.add_argument(
        "--detector-config", help="Optional detector YAML for a standalone adaptation config"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--eval-manifest", required=True)
    parser.add_argument("--expert-ckpts", nargs=5, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--frame-num", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--use-face-crop", dest="use_face_crop", action="store_true", default=True)
    parser.add_argument("--no-face-crop", dest="use_face_crop", action="store_false")
    args = parser.parse_args()

    if args.detector_config:
        cfg = {**read_yaml(args.detector_config), **read_yaml(args.config)}
        args.config_inputs = [args.detector_config]
    else:
        definition = read_yaml(args.config)
        if "settings" in definition:
            settings_path = Path(args.config).parent / definition["settings"]
            settings = read_yaml(settings_path)
            cfg = {**settings["detector"], **settings["adapt"]}
            args.config_inputs = [str(settings_path)]
        else:
            # A resolved configuration saved with a completed run is also executable.
            cfg = definition
            args.config_inputs = []
    runtime = cfg["runtime"]
    target = cfg["target_adaptation"]
    if args.seed is not None:
        runtime["seed"] = args.seed
    if args.num_workers is not None:
        runtime["num_workers"] = args.num_workers
    if args.frame_num is not None:
        target["frame_num"] = args.frame_num
    if args.batch_size is not None:
        target["batch_size"] = args.batch_size
    args.batch_size = target["batch_size"]
    args.num_workers = runtime["num_workers"]
    seed_everything(runtime["seed"])
    run_cycle(args, cfg, get_device(args.device))


if __name__ == "__main__":
    main()
