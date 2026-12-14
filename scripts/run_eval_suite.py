"""Evaluate four-agent cohorts, then match serial budgets to realised team tokens."""

import argparse
import logging
from copy import deepcopy
from pathlib import Path

from legion.harbor.spec import substitute
from legion.models import load_spec_yaml
from legion.sweep import _match_cell_tokens, _team_token_budgets

from smol_swarm import BENCHMARKS, ROOT, namespace
from smol_swarm.benchmarks import selectors
from smol_swarm.jobs import run_cell, validate

logger = logging.getLogger(__name__)


def make_arm(team, mode, evidence=None):
    """Derive independent and serial controls from the same model and task."""
    cell = deepcopy(team)
    if mode == "team":
        return cell
    if mode not in {"serial", "parallel"}:
        raise ValueError(mode)
    cell["mode"] = mode
    for key in ("resources", "tools", "team_file"):
        cell.pop(key, None)
    loop = cell["loop"] = {
        "prompt": "Solve the problem and write your final answer to /app/answer.txt.",
        "every": "turn_end",
        "while": {
            "until": "30m",
            "until_from": "first_turn",
            "max_rounds": 1,
            "agent_output_tokens": 49152,
        },
        "final": cell["loop"]["final"],
    }
    if mode == "serial":
        cell.pop("selector")
        cell["agents"]["count"] = cell["workers"]["agents_per_worker"] = 1
        cell["limits"]["run_timeout_seconds"] = 6000
        loop["start_prompt"] = loop["prompt"]
        loop["prompt"] = "Check the solution independently and update /app/answer.txt if needed."
        loop["while"].pop("max_rounds")
        loop["while"]["until"] = "90m"
        if evidence is not None:
            _, budgets = _team_token_budgets(evidence)
            _match_cell_tokens(cell, cell, budgets)
    return cell


def evaluate(args, name, owner):
    bench = BENCHMARKS["benchmarks"][name]
    env = {"HF_NAMESPACE": owner, "BOARD_SPACE": "smol-preview"}
    path = ROOT / "evaluation/specs" / f"{name}.yaml"
    base = substitute(load_spec_yaml(path.read_text()), env)
    base["model"] = args.model or BENCHMARKS["model"]
    base["inference"]["revision"] = args.revision or BENCHMARKS["revision"]
    tasks = [base["task"]["selector"]] if args.dry_run else selectors(bench)[: args.limit]
    destination = substitute(bench["export"], env) + "/" + args.label
    print(f"{name} | {base['model']}@{base['inference']['revision']} | {destination}")
    budgets = {}
    for mode in ("team", "parallel", "serial"):
        for task in tasks:
            if Path(task).name != task or task in (".", ".."):
                raise ValueError("Invalid task selector")
            base["task"]["selector"] = task
            root = args.output / name / args.label / task
            evidence = root / "team" if mode == "serial" and not args.dry_run else None
            if evidence and budgets[task] is None:
                logger.warning(
                    "Skipping unmatched serial for %s after team timeout without usage", task
                )
                continue
            cell = make_arm(base, mode, evidence)
            validate(cell)
            if args.dry_run:
                title = (
                    "serial (match realised Team@4 output per task)"
                    if mode == "serial"
                    else f"{mode}@4"
                )
                print(f"  {title} | {task} | {bench['repo']}@{bench['revision']}")
                continue
            output = root / mode
            arms = run_cell(
                cell,
                output,
                f"{destination}/{task}/{mode}",
                resume=args.resume,
                team_budget=budgets[task] if mode == "serial" else None,
            )
            if mode == "team":
                budgets[task] = arms["Team@4"]["output_tokens"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS["benchmarks"])
    parser.add_argument("--label", choices=["base", "sft"], default="base")
    parser.add_argument("--model", help="Hub model ID, required for SFT")
    parser.add_argument("--revision", help="Model revision, required for a custom model")
    parser.add_argument("--limit", type=int, help="First N tasks per benchmark")
    parser.add_argument("--output", type=Path, default=Path("exports"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate one offline example per arm"
    )
    args = parser.parse_args()
    if args.label == "sft" and not args.model or args.model and not args.revision:
        parser.error("Supply --model and --revision for SFT or a custom model")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    owner = namespace(args.dry_run)
    for name in [args.benchmark] if args.benchmark else BENCHMARKS["benchmarks"]:
        evaluate(args, name, owner)


if __name__ == "__main__":
    main()
