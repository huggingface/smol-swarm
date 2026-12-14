"""Shared repository paths, Hub defaults and JSONL streams."""

import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = yaml.safe_load((ROOT / "evaluation/benchmarks.yaml").read_text())
RECIPE = ROOT / "recipes/SmolSwarm-9B/sft/config_sft.yaml"


def namespace(dry_run=False):
    """Resolve an explicit namespace or the token owner, offline for previews."""
    if value := os.getenv("HF_NAMESPACE"):
        return value
    if dry_run:
        return "your-username"
    from huggingface_hub import whoami

    return whoami()["name"]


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
