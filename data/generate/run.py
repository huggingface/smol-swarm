"""Materialize a math task matrix and launch one HF Jobs swarm per problem."""

import argparse
import logging
import re
import tempfile
from pathlib import Path

from huggingface_hub import HfApi
from legion.harbor.spec import substitute
from legion.models import load_spec_yaml
from legion.profiles import overlay
from legion.sweep import SweepConfig

from smol_swarm import BENCHMARKS, namespace, rows
from smol_swarm.jobs import run_cell, validate

logger = logging.getLogger(__name__)
HERE = Path(__file__).parent
VERIFIER = """#!/bin/bash
set -eu
mkdir -p /logs/verifier
python - <<'PYTHON'
from pathlib import Path
answer = Path('/app/answer.txt')
correct = answer.exists() and answer.read_text().strip() == Path('/tests/reference.txt').read_text().strip()
Path('/logs/verifier/reward.txt').write_text(str(int(correct)))
PYTHON
"""


def write_task(root, row):
    """Keep the reference in the verifier's separate environment."""
    name = row["task"]
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,30}", name):
        raise ValueError(f"Invalid task ID {name!r}")
    if not row["problem"].strip() or not str(row["reference"]).strip():
        raise ValueError("Empty question or reference")
    task = root / "tasks" / name
    (task / "tests").mkdir(parents=True)
    (task / "instruction.md").write_text(
        "Solve independently using local tools and the team board. "
        "Write only the answer to /app/answer.txt.\n\nProblem:\n\n" + row["problem"]
    )
    (task / "tests/reference.txt").write_text(str(row["reference"]))
    verify = task / "tests/test.sh"
    verify.write_text(VERIFIER)
    verify.chmod(0o755)
    (task / "task.toml").write_text(f'''schema_version = "1.4"
artifacts = ["/app/answer.txt"]

[task]
name = "smol-swarm/{name}"
version = "0.1.0"

[agent]
network_mode = "allowlist"
timeout_sec = 3600

[environment]
docker_image = "{BENCHMARKS["image"]}"
network_mode = "allowlist"
cpus = 1
memory_mb = 2048

[verifier]
environment_mode = "separate"
network_mode = "allowlist"
timeout_sec = 180
''')


def plan(tasks, owner, revision):
    sweep = SweepConfig.model_validate(load_spec_yaml((HERE / "sweep.yaml").read_text()))
    team = load_spec_yaml((HERE / sweep.spec).read_text())
    base = overlay(team, sweep.overrides)
    template = sweep.matrix["problem"]["first"]
    for task in tasks:
        env = {
            "HF_NAMESPACE": owner,
            "TRAIN_TASK": task,
            "TRAIN_REVISION": revision,
            "BOARD_SPACE": "smol-preview",
        }
        cell = substitute(overlay(base, template), env)
        validate(cell)
        yield cell, sweep.run_timeout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems", type=Path, help="JSONL with task, problem and reference")
    parser.add_argument("--output", type=Path, default=Path("runs/traces"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.problems and not args.dry_run:
        parser.error("--problems is required to submit jobs")
    owner = namespace(args.dry_run)
    repo = f"{owner}/smol-swarm-tasks"
    problems = (
        rows(args.problems)
        if args.problems
        else [{"task": "train-001", "problem": "Compute 2+2.", "reference": "4"}]
    )
    tasks = []
    with tempfile.TemporaryDirectory() as directory:
        for row in problems:
            write_task(Path(directory), row)
            tasks.append(row["task"])
        if not tasks:
            parser.error("No problems")
        revision = "0" * 40
        if not args.dry_run:
            api = HfApi()
            api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
            revision = api.upload_folder(
                repo_id=repo, repo_type="dataset", folder_path=directory
            ).oid
    failed = []
    for cell, timeout in plan(tasks, owner, revision):
        task = cell["task"]["selector"]
        destination = f"hf://buckets/{cell['bucket_id']}/exports/{revision}/{task}"
        print(f"{task} | team@4 | {destination}")
        if not args.dry_run:
            output = args.output / task
            if (output / "cell.json").is_file() or (output / "index.jsonl").is_file():
                print(f"Skipping existing export for {task}")
                continue
            try:
                run_cell(cell, output, destination, timeout=timeout, resume=True, evaluation=False)
            except Exception as error:  # noqa: BLE001 - isolate each paid cell, report failures at exit
                logger.error("Generation failed for %s (%s)", task, type(error).__name__)
                failed.append(task)
    if failed:
        raise SystemExit(f"Failed tasks: {', '.join(failed)}")


if __name__ == "__main__":
    main()
