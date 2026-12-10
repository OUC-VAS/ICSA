"""Read a protocol and its shared Xception settings for either pipeline stage."""

from pathlib import Path

import yaml


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_experiment(path):
    path = Path(path)
    protocol = read_yaml(path)
    settings = read_yaml(path.parent / protocol["settings"])
    return protocol, settings


def domain_suites(protocol):
    if "domain_suites" in protocol:
        return protocol["domain_suites"]
    return {domain: suite for suite, domains in protocol["suites"].items() for domain in domains}


def source_directory(settings, suite):
    return Path(settings["source_models"]) / suite
