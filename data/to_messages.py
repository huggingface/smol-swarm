"""Write TRL conversations to JSONL and optionally publish a public training split."""

import argparse
import hashlib
from pathlib import Path

from datasets import Dataset, Features, Json, List
from huggingface_hub.errors import HFValidationError
from huggingface_hub.utils import validate_repo_id

from smol_swarm import hub_id, rows, write_rows
from smol_swarm.messages import training_example


def convert(source):
    for row in rows(source):
        yield training_example(row)


def training_dataset(path):
    # Preserve heterogeneous tool arguments without padding missing keys with nulls.
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return Dataset.from_generator(
        fingerprint=digest,
        generator=rows,
        gen_kwargs={"path": path},
        features=Features({"messages": List(Json()), "tools": List(Json())}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--dataset", default="smol-swarm-sft", help="Dataset name or owner/name")
    parser.add_argument("--config", default="clean_relaxed_collab", help="Dataset configuration")
    args = parser.parse_args()
    if not args.dataset.strip() or not args.config.strip():
        parser.error("Supply a dataset name and a nonempty config")
    if args.push:
        args.dataset = hub_id(args.dataset)
        try:
            validate_repo_id(args.dataset)
        except HFValidationError as error:
            parser.error(f"--dataset: {error}")
    write_rows(args.output, convert(args.input))
    if not args.output.stat().st_size:
        raise SystemExit(
            "No training conversations survived filtering. Generate more traces before publishing."
        )
    if args.push:
        training_dataset(args.output).push_to_hub(
            args.dataset,
            config_name=args.config,
            split="train",
            private=False,
        )


if __name__ == "__main__":
    main()
