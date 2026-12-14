"""Write TRL conversations to JSONL and optionally publish a private training split."""

import argparse
import hashlib
from pathlib import Path

from datasets import Dataset, Features, Json, List

from smol_swarm import namespace, rows, write_rows
from smol_swarm.messages import messages


def convert(source):
    for row in rows(source):
        yield {"messages": messages(row["steps"])}


def training_dataset(path):
    # Preserve heterogeneous tool arguments without padding missing keys with nulls.
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return Dataset.from_generator(
        fingerprint=digest,
        generator=rows,
        gen_kwargs={"path": path},
        features=Features({"messages": List(Json())}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    write_rows(args.output, convert(args.input))
    if args.push:
        training_dataset(args.output).push_to_hub(
            f"{namespace()}/smol-swarm-sft",
            config_name="clean_relaxed_collab",
            split="train",
            private=True,
        )


if __name__ == "__main__":
    main()
