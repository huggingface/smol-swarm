"""Drop exact or normalized matches against both pinned benchmark instruction sets."""

import argparse
import re
import unicodedata
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from smol_swarm import BENCHMARKS, rows, write_rows
from smol_swarm.benchmarks import selectors


def normalize(problem):
    # Preserve operators and digits. Remove TeX math delimiters and whitespace.
    value = unicodedata.normalize("NFKC", problem).casefold()
    return re.sub(r"\s+|\$|\\[()\[\]]", "", value)


def benchmark_problems():
    for bench in BENCHMARKS["benchmarks"].values():
        root = Path(
            snapshot_download(
                bench["repo"],
                repo_type="dataset",
                revision=bench["revision"],
                allow_patterns=["tasks/*/instruction.md"],
            )
        )
        for task in selectors(bench):
            path = root / "tasks" / task / "instruction.md"
            if not path.is_file():
                path = Path(
                    hf_hub_download(
                        bench["repo"],
                        f"tasks/{task}/instruction.md",
                        repo_type="dataset",
                        revision=bench["revision"],
                        force_download=True,
                    )
                )
            instruction = path.read_text()
            _, marker, problem = instruction.partition("\nProblem:\n")
            if not marker or not problem.strip():
                raise ValueError(f"Unexpected instruction format for {task}")
            yield problem.strip()


def disjoint(records, problems):
    exact = set(problems)
    normalized = {normalize(p) for p in exact}
    for record in records:
        if record["problem"] not in exact and normalize(record["problem"]) not in normalized:
            yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_rows(args.output, disjoint(rows(args.input), benchmark_problems()))


if __name__ == "__main__":
    main()
