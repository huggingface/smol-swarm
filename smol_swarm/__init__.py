"""Shared repository paths, Hub defaults and JSONL streams."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "evaluation/benchmarks.yaml"
BENCHMARKS = yaml.safe_load(MANIFEST.read_text())


def namespace(dry_run=False):
    """Use the logged-in account, or an offline placeholder for previews."""
    if dry_run:
        return "your-username"
    from huggingface_hub import HfApi

    return HfApi().whoami()["name"]


def hub_id(target, owner=None):
    """Qualify bare Hub names without looking up the user for explicit IDs."""
    return target if "/" in target else f"{owner or namespace()}/{target}"


def model_id_or_path(target, owner=None):
    return target if Path(target).exists() else hub_id(target, owner)


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_rows(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=stream)
