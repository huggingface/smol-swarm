"""Launch a Legion team on existing Harbor tasks or upload answer-file problems."""

import argparse
import json
import logging
import re
import tempfile
from pathlib import Path

from huggingface_hub import HfApi
from legion.harbor.spec import substitute
from legion.models import load_spec_yaml
from legion.profiles import overlay
from legion.sweep import SweepConfig

from smol_swarm import BENCHMARKS, hub_id, namespace, rows
from smol_swarm.benchmarks import check_task
from smol_swarm.jobs import (
    ControllerBusy,
    agent_count,
    resolve_paths,
    resolve_targets,
    run_cell,
    validate,
)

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


def plan(tasks, owner, revision=None, *, team=None, repo=None):
    """Render a fixed team per selector. Custom specs own their tools and export bucket."""
    sweep = SweepConfig.model_validate(load_spec_yaml((HERE / "sweep.yaml").read_text()))
    path = team or HERE / sweep.spec
    base = load_spec_yaml(path.read_text())
    if team is None:
        base = overlay(overlay(base, sweep.overrides), sweep.matrix["problem"]["first"])
    if repo:
        base["task"]["repo"] = repo
    if revision:
        base["task"]["revision"] = revision
    for task in tasks:
        env = {
            "TRAIN_TASK": task,
            "TRAIN_REVISION": revision or "main",
            "BOARD_SPACE": "smol-preview",
        }
        cell = substitute(base, env)
        cell["task"]["selector"] = check_task(task)
        cell.setdefault("mode", "team")
        cell.setdefault("bucket_id", "smol-swarm-traces")
        resolve_targets(cell, owner)
        resolve_paths(cell, path)
        validate(cell)
        yield cell, sweep.run_timeout


def task_list(path):
    tasks = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            tasks.append(check_task(json.loads(line)["task"] if line.startswith("{") else line))
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Expected a nonempty list of unique tasks")
    return tasks


def upload_problems(problems, repo, dry_run):
    tasks = []
    with tempfile.TemporaryDirectory() as directory:
        for row in problems:
            write_task(Path(directory), row)
            tasks.append(row["task"])
        if not tasks:
            raise ValueError("No problems")
        upload_id = None
        if not dry_run:
            api = HfApi()
            api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
            upload_id = api.upload_folder(
                repo_id=repo, repo_type="dataset", folder_path=directory
            ).oid
    return tasks, upload_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--problems", type=Path, help="JSONL with task, problem and reference")
    source.add_argument("--tasks", type=Path, help="One selector or JSON object with task per line")
    parser.add_argument("--team", type=Path, help="Legion team YAML")
    parser.add_argument("--repo", help="Override task.repo for existing Harbor tasks")
    parser.add_argument("--revision", help="Override task.revision for existing Harbor tasks")
    parser.add_argument("--output", type=Path, default=Path("runs/traces"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--namespace", help="Hub account or organization for artifacts")
    args = parser.parse_args()
    if not args.tasks and (args.repo or args.revision):
        parser.error("--repo and --revision require --tasks")
    if bool(args.repo) != bool(args.revision):
        parser.error("Supply --repo and --revision together")
    owner = args.namespace or namespace(args.dry_run)
    upload_id = None
    if args.tasks:
        tasks = task_list(args.tasks)
        repo, revision = args.repo, args.revision
        if not args.team and not (repo and revision):
            parser.error("Supply --team or both --repo and --revision for existing tasks")
    else:
        if not args.problems and not args.dry_run:
            parser.error("Supply --tasks or --problems to submit jobs")
        problems = (
            rows(args.problems)
            if args.problems
            else [{"task": "train-001", "problem": "Return the word ready.", "reference": "ready"}]
        )
        repo = hub_id("smol-swarm-tasks", owner)
        tasks, upload_id = upload_problems(problems, repo, args.dry_run)
        revision = "main"
    # Only the answer-file example uses the sweep's worked-example prompts.
    team = args.team or (HERE / "team.yaml" if args.tasks else None)
    try:
        cells = plan(tasks, owner, revision, team=team, repo=repo)
        generate(cells, args.output, args.dry_run, upload_id=upload_id)
    except ValueError as error:
        parser.error(str(error))


def generate(cells, root, dry_run, *, upload_id=None):
    failed = []
    export_id = upload_id
    for cell, timeout in cells:
        task = cell["task"]["selector"]
        revision = cell["task"].get("revision", "main")
        # Separate exports by dataset commit without changing the requested task revision.
        if not dry_run and export_id is None:
            export_id = HfApi().dataset_info(cell["task"]["repo"], revision=revision).sha
        destination = f"hf://buckets/{cell['bucket_id']}/exports/{export_id or revision}/{task}"
        print(
            f"{cell['task']['repo']}@{revision} | {task} | {cell['mode']}@{agent_count(cell)} | {destination}"
        )
        if not dry_run:
            output = root / task
            if (output / "cell.json").is_file() or (output / "index.jsonl").is_file():
                print(f"Skipping existing export for {task}")
                continue
            try:
                run_cell(cell, output, destination, timeout=timeout, resume=True, evaluation=False)
            except ControllerBusy as error:
                previous = f" Failed tasks: {', '.join(failed)}." if failed else ""
                raise SystemExit(f"Stopped at {task}. {error}{previous}") from None
            except Exception as error:  # noqa: BLE001 - isolate each paid cell, report failures at exit
                logger.error("Generation failed for %s (%s)", task, type(error).__name__)
                failed.append(task)
    if failed:
        raise SystemExit(f"Failed tasks: {', '.join(failed)}")


if __name__ == "__main__":
    main()
