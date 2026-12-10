#!/usr/bin/env python3
"""Launch within-category or cross-category tasks with the ordered source experts."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from train_source.experiment import domain_suites, load_experiment, source_directory

from .data import dataset_reference
from .model_bridge import resolve_latest_expert_ckpt

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_DIR = Path("protocols_json/cross_category")

ALIASES = {
    "styleganxl": "StyleGANXL",
    "stylegan-xl": "StyleGANXL",
    "dit": "DiT",
    "dit-xl/2": "DiT",
    "inswapper": "inswap",
}


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def load_protocols(registry):
    """Require identical ordered source lists in protocols and checkpoint plans."""
    domains = list(registry["domain_suites"])
    source = read_json(PROTOCOL_DIR / "source_train_protocol.json")
    protocols = {None: source}
    for target in domains:
        protocols[target] = read_json(PROTOCOL_DIR / f"cross_category_{target}.json")
    base = PROTOCOL_DIR.parent / "within_category"
    for target, protocol in protocols.items():
        expected = [d for d in domains if d != target]
        if protocol["dataset_name"] != "cross_category" or protocol["source_domains"] != expected:
            raise ValueError(
                f"{target}: protocol source order differs from cross_category registry"
            )
        for split in ("train", "val"):
            refs = [f"{base}/source/{d}_ff.json#{split}" for d in expected]
            if protocol[f"source_{split}_manifest"] != refs:
                raise ValueError(f"{target}: wrong source {split} manifest order")
        if target is not None:
            if protocol["target_domain"] != target:
                raise ValueError(f"{target}: wrong target_domain")
            for split in ("train", "val", "test"):
                if protocol[f"target_{split}_manifest"] != f"{base}/target/{target}_ff.json#target":
                    raise ValueError(
                        f"{target}: target adaptation/evaluation must use the target pool"
                    )
    return protocols


def validate_split(registry, protocols):
    """Check real identities using frame paths, not domain-suffixed video IDs.

    Also checks all real/fake frame paths for train/val/target overlap across the six methods.
    The 579/140/140 counts refer to real videos.
    """
    source = protocols[None]
    real_pools = {}
    all_frames = {split: set() for split in ("train", "val", "target")}
    for index, domain in enumerate(registry["domain_suites"]):
        references = [
            source["source_train_manifest"][index],
            source["source_val_manifest"][index],
            protocols[domain]["target_train_manifest"],
        ]
        for reference, expected in zip(references, (579, 140, 140)):
            path, split = reference.rsplit("#", 1)
            groups = next(iter(read_json(path).values()))
            real = next(v[split] for k, v in groups.items() if "real" in k.lower())
            fake = next(v[split] for k, v in groups.items() if "fake" in k.lower())
            identities = set()
            for record in real.values():
                if not record["frames"]:
                    raise ValueError(f"{domain}/{split}: empty real video")
                for frame in record["frames"]:
                    if "FaceForensics++/original_sequences/youtube/" not in frame:
                        raise ValueError(f"{domain}/{split}: unexpected real-image origin")
                    identities.add(Path(frame).parent.name)
            if len(real) != expected or len(identities) != expected:
                raise ValueError(
                    f"{domain}/{split}: expected {expected} real videos, got {len(identities)}"
                )
            if split in real_pools and identities != real_pools[split]:
                raise ValueError(f"{domain}/{split}: FF++ identities differ across domains")
            real_pools[split] = identities
            for record in list(real.values()) + list(fake.values()):
                all_frames[split].update(record["frames"])
    for left, right in (("train", "val"), ("train", "target"), ("val", "target")):
        if real_pools[left] & real_pools[right] or all_frames[left] & all_frames[right]:
            raise ValueError(f"Cross-domain split leakage: {left} overlaps {right}")


def main():
    parser = argparse.ArgumentParser(description="Plan or run a five-expert adaptation experiment.")
    parser.add_argument(
        "--config", default=os.getenv("CONFIG") or "configs/cross_category_xception.yaml"
    )
    parser.add_argument("--suite", choices=("FR", "FS", "EFS"))
    parser.add_argument("--targets", nargs="+", default=os.getenv("TARGETS", "").split() or None)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--output-root", default=os.getenv("OUTPUT_ROOT"))
    parser.add_argument(
        "--checkpoint-template", help="Checkpoint path template with {suite} and {domain}"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without creating outputs"
    )
    parser.add_argument(
        "--check", action="store_true", help="Validate protocol and input checkpoints"
    )
    args = parser.parse_args()

    protocol, settings = load_experiment(args.config)
    suites = domain_suites(protocol)
    cross = "domain_suites" in protocol
    if cross:
        if args.suite:
            parser.error("Cross-category tasks span all three suites")
        protocols = load_protocols(protocol)
        validate_split(protocol, protocols)
        domains = list(suites)
    else:
        domains = protocol["suites"][args.suite] if args.suite else list(suites)

    names = {d.lower(): d for d in domains}
    targets = (
        domains
        if args.targets is None
        else [names.get(t.lower(), ALIASES.get(t.lower(), t)) for t in args.targets]
    )
    if len(set(targets)) != len(targets) or set(targets) - set(domains):
        parser.error(f"Targets must be unique members of {domains}")
    seeds = (
        args.seeds
        or [int(s) for s in os.getenv("SEEDS", "").split()]
        or [settings["adapt"]["runtime"]["seed"]]
    )
    if len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        parser.error("Seeds must be distinct nonnegative integers")

    output_root = Path(args.output_root or protocol["output_root"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    jobs = []
    missing = set()
    for target in targets:
        suite = suites[target]
        if cross:
            task = protocols[target]
            sources = task["source_domains"]
            train_ref, eval_ref = task["target_train_manifest"], task["target_test_manifest"]
        else:
            sources = [d for d in protocol["suites"][suite] if d != target]
            train_ref = eval_ref = dataset_reference(target, "target")
        checkpoints = []
        for domain in sources:
            if args.checkpoint_template:
                path = args.checkpoint_template.format(
                    suite=suites[domain], domain=domain, method="msfda"
                )
            else:
                folder = source_directory(settings, suites[domain])
                if not cross and os.environ.get("SOURCE_ROOT"):
                    folder = Path(os.environ["SOURCE_ROOT"])
                path = str(folder / domain / "ckpt_best.pth")
            checkpoints.append(path)
            if (args.check or cross) and not (ROOT / path).is_file():
                if cross:
                    missing.add(path)
                else:
                    # Within-category runs also accept timestamped source checkpoints.
                    try:
                        resolve_latest_expert_ckpt(str(ROOT / path))
                    except FileNotFoundError:
                        missing.add(path)
        for seed in seeds:
            parent = output_root if cross else output_root / suite
            output = parent / target / f"seed{seed}_{stamp}"
            # Execute the recorded settings even if the shared YAML is edited mid-run.
            config_path = (
                output / "cross_category_config.yaml" if cross and not args.dry_run else args.config
            )
            command = [
                sys.executable,
                "-m",
                "adapt.run",
                "--config",
                str(config_path),
                "--train-manifest",
                train_ref,
                "--eval-manifest",
                eval_ref,
                "--expert-ckpts",
                *checkpoints,
                "--seed",
                str(seed),
                "--output-dir",
                str(output),
            ]
            jobs.append((target, seed, output, command, checkpoints))

    if missing and (args.check or not args.dry_run):
        parser.error("Missing source checkpoints:\n" + "\n".join(sorted(missing)))
    if args.check:
        print(f"Checked {len(jobs)} adaptation tasks.")
        return
    for target, seed, output, command, checkpoints in jobs:
        print(shlex.join(command), flush=True)
        if args.dry_run:
            continue
        if cross:
            dest = ROOT / output
            dest.mkdir(parents=True, exist_ok=False)
            cfg = {**settings["detector"], **settings["adapt"]}
            cfg["runtime"] = {**cfg["runtime"], "seed": seed}
            (dest / "cross_category_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            record = dict(
                method="msfda",
                stage="adapt",
                domain=target,
                seed=seed,
                dataset_name="cross_category",
                protocol=protocols[target],
                original_config=args.config,
                source_checkpoints=checkpoints,
                commands=[command],
            )
            (dest / "cross_category_run.json").write_text(json.dumps(record, indent=2) + "\n")
        env = dict(os.environ, PYTHONHASHSEED=str(seed), CUBLAS_WORKSPACE_CONFIG=":4096:8")
        subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
