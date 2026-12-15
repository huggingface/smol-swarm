"""Evaluate fixed-size Legion teams, then match serial budgets to realised team tokens."""

import argparse
import logging
from copy import deepcopy
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError
from legion.buckets import bucket_url
from legion.harbor.spec import substitute
from legion.models import load_spec_yaml
from legion.sweep import _match_cell_tokens, _team_token_budgets

from smol_swarm import MANIFEST, hub_id, namespace
from smol_swarm.benchmarks import check_task, manifest, selectors
from smol_swarm.jobs import (
    agent_count,
    resolve_paths,
    resolve_targets,
    run_cell,
    validate,
    validate_eval_team,
)

logger = logging.getLogger(__name__)


def make_arm(team, mode, evidence=None, *, benchmark=None):
    """Derive independent and serial controls from the same model and task."""
    cell = deepcopy(team)
    if mode == "team":
        return cell
    if mode not in {"serial", "parallel"}:
        raise ValueError(mode)
    cell["mode"] = mode
    if cell.get("agents", {}).get("roles"):
        # Independent controls use the shared model and loop without team roles.
        cell["agents"] = {"count": agent_count(team)}
    for key in ("resources", "tools", "team_file"):
        cell.pop(key, None)
    benchmark = benchmark or {}
    team_loop = team["loop"]
    loop = cell["loop"] = {
        "prompt": benchmark.get(
            "solo_prompt", "Complete the task independently following its instructions."
        ),
        "every": "turn_end",
        "while": {
            "until": team_loop["while"]["until"],
            "until_from": "first_turn",
            "max_rounds": 1,
            "agent_output_tokens": team_loop["while"]["agent_output_tokens"],
        },
    }
    if "final" in team_loop:
        loop["final"] = team_loop["final"]
    if mode == "serial":
        cell.pop("selector", None)
        cell["agents"]["count"] = cell.setdefault("workers", {})["agents_per_worker"] = 1
        cell.setdefault("limits", {})["run_timeout_seconds"] = 6000
        loop["start_prompt"] = loop["prompt"]
        loop["prompt"] = benchmark.get("review_prompt", "Check your work and correct any errors.")
        loop["while"].pop("max_rounds")
        loop["while"]["until"] = "90m"
        if evidence is not None:
            _, budgets = _team_token_budgets(evidence)
            _match_cell_tokens(cell, cell, budgets)
    return cell


def evaluate(args, name, owner):
    path = getattr(args, "benchmarks", MANIFEST)
    config = manifest(path)
    env = {"BOARD_SPACE": "smol-preview"}
    bench = substitute(config["benchmarks"][name], env)
    spec = path.parent / bench.get("spec", f"specs/{name}.yaml")
    base = substitute(load_spec_yaml(spec.read_text()), env)
    validate_eval_team(base)
    resolve_paths(base, spec)
    base["model"] = args.model or config.get("model", base["model"])
    base["inference"]["revision"] = args.revision or config.get(
        "revision", base["inference"].get("revision")
    )
    base["task"].update(repo=bench["repo"], revision=bench["revision"])
    # A manifest URL may already include a custom export prefix.
    target = bench.get("export", base.get("bucket_id", "smol-swarm-evals"))
    prefix = name
    if target.startswith("hf://buckets/"):
        parts = target.removeprefix("hf://buckets/").rstrip("/").split("/", 2)
        if len(parts) < 2:
            raise ValueError("Expected hf://buckets/owner/name")
        target = "/".join(parts[:2])
        if len(parts) == 3:
            prefix = parts[2]
    base["bucket_id"] = target
    resolve_targets(base, owner)
    bench["repo"] = base["task"]["repo"]
    destination = f"{bucket_url(base['bucket_id'])}/{prefix}/{args.label}"
    count = agent_count(base)
    if not base.get("loop"):
        raise ValueError(f"{name} needs a shared loop for parallel and serial controls")
    if args.dry_run and not bench.get("tasks"):
        tasks = [base["task"]["selector"]]
    else:
        tasks = selectors(bench)[: 1 if args.dry_run else args.limit]
    print(f"{name} | {base['model']}@{base['inference']['revision']} | {destination}")
    budgets = {}
    for mode in ("team", "parallel", "serial"):
        for task in tasks:
            base["task"]["selector"] = check_task(task)
            root = args.output / name / args.label / task
            evidence = root / "team" if mode == "serial" and not args.dry_run else None
            if evidence and budgets[task] is None:
                logger.warning(
                    "Skipping unmatched serial for %s after team timeout without usage", task
                )
                continue
            cell = make_arm(base, mode, evidence, benchmark=bench)
            validate(cell)
            if args.dry_run:
                title = (
                    f"serial (match realised Team@{count} output per task)"
                    if mode == "serial"
                    else f"{mode}@{count}"
                )
                print(f"  {title} | {task} | {bench['repo']}@{bench['revision']}")
                continue
            output = root / mode
            arms = run_cell(
                cell,
                output,
                f"{destination}/{task}/{mode}",
                resume=args.resume,
                vote_enabled=bench.get("vote", True),
                team_budget=budgets[task] if mode == "serial" else None,
            )
            if mode == "team":
                budgets[task] = arms[f"Team@{count}"]["output_tokens"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=MANIFEST)
    parser.add_argument("--benchmark", help="One benchmark key from the manifest")
    parser.add_argument("--label", choices=["base", "sft"], default="base")
    parser.add_argument("--model", help="Override the base or SFT Hub model ID")
    parser.add_argument("--revision", help="Model revision, required for a custom model")
    parser.add_argument("--limit", type=int, help="First N tasks per benchmark")
    parser.add_argument("--output", type=Path, default=Path("exports"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate one offline example per arm"
    )
    parser.add_argument("--namespace", help="Hub account or organization for artifacts")
    args = parser.parse_args()
    try:
        benchmarks = manifest(args.benchmarks)["benchmarks"]
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    if args.benchmark and args.benchmark not in benchmarks:
        parser.error(f"Choose --benchmark from {', '.join(benchmarks)}")
    if bool(args.model) != bool(args.revision):
        parser.error("Supply --model and --revision together for a custom model")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    owner = args.namespace or namespace(args.dry_run)
    if args.label == "sft" and not args.model:
        args.model = hub_id("SmolSwarm-9B-SFT", owner)
        # Pin one checkpoint across every arm and benchmark in this run.
        try:
            args.revision = "main" if args.dry_run else HfApi().model_info(args.model).sha
        except RepositoryNotFoundError:  # Includes GatedRepoError.
            parser.error(
                f"Cannot access {args.model}. Train and publish it first, check your access "
                "and --namespace, or specify --model and --revision."
            )
    for name in [args.benchmark] if args.benchmark else benchmarks:
        evaluate(args, name, owner)


if __name__ == "__main__":
    main()
