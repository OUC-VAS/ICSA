"""Train each source expert independently and reuse completed checkpoints."""

import argparse
import os
import shlex
import subprocess
import sys

from .checkpoints import require_complete_source
from .experiment import domain_suites, load_experiment, source_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("FR", "FS", "EFS"))
    parser.add_argument("--config", default="configs/within_category_xception.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    protocol, settings = load_experiment(args.config)
    training = settings["train_source"]
    epochs = training["nEpochs"] - training["start_epoch"] + 1
    seed = int(os.getenv("SEED", training["manualSeed"]))
    output = os.environ.get("SOURCE_ROOT") or str(source_directory(settings, args.suite))
    env = dict(os.environ, PYTHONHASHSEED=str(seed), CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for domain, suite in domain_suites(protocol).items():
        if suite != args.suite:
            continue
        name = domain + "_ff"
        checkpoint = f"{output}/{domain}/ckpt_best.pth"
        command = [
            sys.executable,
            "-m",
            "train_source.train",
            "--config",
            args.config,
            "--seed",
            str(seed),
            "--source-models",
            output,
            "--train_dataset",
            name,
            "--test_dataset",
            name,
            "--val_dataset",
            name,
        ]
        if args.dry_run:
            print(shlex.join(command))
            continue
        if os.getenv("FORCE") != "1":
            try:
                require_complete_source(
                    checkpoint, "msfda", expected_epochs=epochs, expected_seed=seed
                )
            except (ValueError, FileNotFoundError):
                pass
            else:
                print(f"Reusing {checkpoint}", flush=True)
                continue
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
