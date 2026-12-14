"""Plot same-checkpoint compute and latency, or compare aligned Base and SFT runs."""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, NullLocator, StrMethodFormatter

from smol_swarm import MANIFEST, rows
from smol_swarm.benchmarks import manifest
from smol_swarm.jobs import checked_arms


def team_size(names):
    sizes = {int(name.split("@")[1]) for name in names if name.startswith("Team@")}
    if len(sizes) != 1:
        raise ValueError("Expected exactly one team size")
    return sizes.pop()


def methods(names):
    k = team_size(names)
    labels = {
        "S1": ("S1", "#1C1817", "o"),
        f"Team@{k}": (f"Team of {k}", "#963022", "o"),
        f"Select@{k}": (f"Select@{k}", "#3366AD", "s"),
        "serial": (f"Serial solo S{k}", "#CB9232", "D"),
        f"Vote@{k}": (f"Vote@{k}", "#2A7B6F", "^"),
        f"Pass@{k}": (f"Pass@{k}", "#5B6B70", "v"),
    }
    for optional in (f"Select@{k}", f"Vote@{k}"):
        if optional not in names:
            del labels[optional]
    if set(names) - labels.keys():
        raise ValueError("Inconsistent team sizes")
    return labels


METRICS = {
    "accuracy": "Accuracy (%)",
    "tokens": "Output tokens (k)",
    "minutes": "Derived latency (min)",
}


def load(source, *, vote_enabled=None):
    """Read Legion per-task summaries, a bucket prefix, or a previously saved CSV."""
    if str(source).startswith("hf://buckets/"):
        with tempfile.TemporaryDirectory() as cache:
            subprocess.run(
                [
                    "hf",
                    "buckets",
                    "sync",
                    str(source),
                    cache,
                    "--include",
                    "**/summary.json",
                    "--include",
                    "**/index.jsonl",
                ],
                check=True,
            )
            return load(cache, vote_enabled=vote_enabled)
    path = Path(source)
    if path.suffix == ".csv":
        frame = pd.read_csv(path, dtype={"task": str}, keep_default_na=False, na_values=[""])
        return frame[~frame.method.str.startswith("Vote@")] if vote_enabled is False else frame
    records = []
    rates = set()
    for file in sorted(path.rglob("summary.json")):
        if any(part.startswith(".partial-") for part in file.parts):
            continue
        doc = json.loads(file.read_text())
        if "per_task" not in doc:
            continue
        rates.add(json.dumps(doc["rates"], sort_keys=True))
        vote = doc.get("vote_enabled", True) if vote_enabled is None else vote_enabled
        for row in doc["per_task"]:
            arms = row["arms"]
            if not vote:
                arms = {name: arm for name, arm in arms.items() if not name.startswith("Vote@")}
            # Unannotated Legion exports leave a timeout's metrics null even when
            # the verifier recorded rewards. Apply the same checks as the runner.
            index = file.with_name("index.jsonl")
            if (
                len(doc["per_task"]) == 1
                and index.is_file()
                and any(arm.get("accuracy") is None for arm in arms.values())
            ):
                first = next(
                    (r for r in rows(index) if r.get("selected") is not False and r.get("trial")),
                    None,
                )
                if not first:
                    raise ValueError(f"Missing Trial records in {index}")
                cell = {
                    "task": {"selector": row["task"].split("/")[-1]},
                    "mode": first["mode"],
                    "agents": {"count": first["planned_agents"]},
                }
                arms = checked_arms(cell, file.parent, vote_enabled=vote)
            team = next((v for n, v in arms.items() if n.startswith("Team@")), {})
            if team.get("outcome") == "timeout" and team.get("output_tokens") is None:
                arms["serial"] = {"outcome": "unmatched", "accuracy": 0.0}
            for method, values in arms.items():
                if not re.fullmatch(r"S1|serial|(?:Team|Select|Vote|Pass)@\d+", method):
                    continue
                outcome = values.get("outcome", "scored")
                records.append(
                    {
                        "task": row["task"],
                        "method": method,
                        "outcome": outcome,
                        "accuracy": None
                        if values.get("accuracy") is None
                        else 100 * values["accuracy"],
                        "tokens": None
                        if values.get("output_tokens") is None
                        else values["output_tokens"] / 1000,
                        "minutes": None
                        if values.get("latency_s") is None
                        else values["latency_s"] / 60,
                        "rates": next(iter(rates)),
                    }
                )
    if not records or len(rates) != 1:
        raise ValueError("Need nonempty Legion summaries at one pair of replay rates")
    return pd.DataFrame(records)


def coverage(frame, other=None):
    """Use the intersection across arms and, for comparisons, across checkpoints."""
    data = frame.copy()
    if "outcome" not in data:
        data["outcome"] = "scored"
    data["unmatched_count"] = (data.outcome == "unmatched").sum()
    for metric in ("tokens", "minutes"):
        data[f"{metric}_measured"] = frame.groupby("method")[metric].transform("count")
        missing = set(frame.loc[frame[metric].isna(), "task"])
        if other is not None:
            missing.update(other.loc[other[metric].isna(), "task"])
        data[f"{metric}_included"] = ~data.task.isin(missing)
    return data


def aggregate(frame, other=None):
    """Bootstrap tasks, keeping the same problem set for every method."""
    if frame.empty or frame.duplicated(["method", "task"]).any() or frame.rates.nunique() != 1:
        raise ValueError("Use a single benchmark and checkpoint at common replay rates")
    frame = coverage(frame, other)
    result = {}
    for key in methods(set(frame.method)):
        group = frame[frame.method == key].sort_values("task")
        if len(group) != frame.task.nunique():
            raise ValueError(f"Unaligned or missing tasks for {key}")
        outcomes = group.outcome
        result[key] = {}
        for metric in METRICS:
            values = group[metric].astype(float)
            if metric == "accuracy":
                # Conservative lower bound. Never drop a failed attempt from the denominator.
                failed = outcomes.isin(
                    ["timeout", "contradictory_vote", "unextractable_vote", "unmatched"]
                )
                values = values.mask((failed & values.isna()) | outcomes.eq("unmatched"), 0)
            else:
                if (values.isna() & ~outcomes.isin(["timeout", "unmatched"])).any():
                    raise ValueError(f"Invalid or missing {metric} measurements for {key}")
                values = values[group[f"{metric}_included"]]
            values = values.to_numpy()
            if (
                not np.isfinite(values).all()
                or (values < 0).any()
                or ((values > 100).any() if metric == "accuracy" else (values == 0).any())
            ):
                raise ValueError(f"Invalid or missing {metric} measurements for {key}")
            if not len(values):
                raise ValueError(f"No common tasks with {metric} measurements across all arms")
            rng = np.random.default_rng(42)
            samples = rng.integers(len(values), size=(2000, len(values)))
            mean = values.mean()
            lo, hi = np.percentile(values[samples].mean(axis=1), [2.5, 97.5])
            result[key][metric] = (mean, max(0, mean - lo), max(0, hi - mean))
    return result


def budget_plot(stats):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    fig.subplots_adjust(top=0.70, bottom=0.22, left=0.07, right=0.97, wspace=0.10)
    s1 = stats["S1"]
    k = team_size(stats)
    team = stats[f"Team@{k}"]
    left.set_ylabel("Accuracy (%)")
    left.set_xlabel("Mean output tokens (k)")
    measured = [m["tokens"][0] for m in stats.values() if np.isfinite(m["tokens"][0])]
    left.set_xlim(left=0, right=max(measured, default=1) * 1.18)
    unit = s1["tokens"][0]
    if np.isfinite(unit):
        top = left.secondary_xaxis("top", functions=(lambda x: x / unit, lambda x: x * unit))
        top.set_xlabel("Solo-equivalent budget")
        top.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    if np.isfinite(team["tokens"][0]):
        left.axvline(team["tokens"][0], color="#963022", ls=":", alpha=0.55)
    right.set_xscale("log")
    right.set_xlabel("Derived critical-path latency (min)")
    right.xaxis.set_minor_locator(NullLocator())
    for method, (label, color, marker) in methods(stats).items():
        item = stats[method]
        y, low, high = item["accuracy"]
        for ax, metric in ((left, "tokens"), (right, "minutes")):
            if ax is right and method in {f"Vote@{k}", f"Pass@{k}"}:
                continue
            x = item[metric][0]
            if not np.isfinite(x):
                continue
            if ax is right and method != "S1":
                ax.plot([s1["minutes"][0], x], [s1["accuracy"][0], y], color=color, lw=1.4)
            ax.errorbar(
                x,
                y,
                yerr=[[low], [high]],
                fmt=marker,
                color=color,
                capsize=3,
                label=label,
                ms=9 if method == f"Team@{k}" else 7,
                zorder=4,
            )
    ratio = stats["serial"]["minutes"][0] / team["minutes"][0]
    if ratio > 1.05:
        right.set_title(f"Team of {k} is {ratio:.1f}× faster than serial solo", pad=34, size=11)
    right.margins(x=0.22)
    lo, hi = right.get_xlim()
    right.set_xticks(np.geomspace(lo, hi, 5))
    right.xaxis.set_major_formatter(StrMethodFormatter("{x:.2g}"))
    right.text(
        0.04, 1.06, "← Faster, higher accuracy ↑", transform=right.transAxes, color="#506060"
    )
    fig.legend(*left.get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False)
    headline = f"Team of {k} scores {team['accuracy'][0]:.1f}%"
    if np.isfinite(team["tokens"][0]):
        headline += f" at {team['tokens'][0]:.1f}k output tokens"
    return fig, headline


def compare_plot(base, sft):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.5))
    fig.subplots_adjust(top=0.73, bottom=0.26, wspace=0.28)
    k = team_size(base)
    labels = methods(base)
    positions = np.arange(len(labels))
    for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
        for offset, stats, name, color in (
            (-0.2, base, "Base", "#8B9999"),
            (0.2, sft, "SFT", "#008E90"),
        ):
            mean, lo, hi = np.array([stats[key][metric] for key in labels]).T
            available = np.isfinite(mean)
            ax.bar(
                positions[available] + offset,
                mean[available],
                width=0.38,
                yerr=[lo[available], hi[available]],
                capsize=2,
                color=color,
                label=name,
            )
        ax.set_xticks(positions, [v[0] for v in labels.values()], rotation=40, ha="right")
        ax.set_title(label, loc="left", size=11, weight="bold")
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.57), ncol=2)
    return fig, (
        f"Team of {k} accuracy   {base[f'Team@{k}']['accuracy'][0]:.1f}% Base   ·   "
        f"{sft[f'Team@{k}']['accuracy'][0]:.1f}% SFT"
    )


def render(frame, other, output, title):
    if other is not None and (
        set(frame.task) != set(other.task)
        or set(frame.method) != set(other.method)
        or set(frame.rates) != set(other.rates)
    ):
        raise ValueError("Base and SFT must cover identical tasks at identical replay rates")
    stats = aggregate(frame, other)
    covered = coverage(frame, other)
    tokens = covered.loc[covered.tokens_included, "task"].nunique()
    minutes = covered.loc[covered.minutes_included, "task"].nunique()
    with plt.rc_context(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#E2EEEE",
            "axes.edgecolor": "#8B9999",
        }
    ):
        fig, headline = (
            budget_plot(stats) if other is None else compare_plot(stats, aggregate(other, frame))
        )
        fig.text(0.07, 0.91, headline, weight="bold", size=16)
        if any(
            "outcome" in data
            and data.outcome.isin(
                ["timeout", "contradictory_vote", "unextractable_vote", "unmatched"]
            ).any()
            for data in (frame, other)
            if data is not None
        ):
            fig.text(
                0.07,
                0.79,
                "Missing grades and unmatched serial runs score zero.",
                size=9,
            )
        fig.text(
            0.07,
            0.85,
            f"{title}   ·   Tasks for accuracy {frame.task.nunique()} / tokens {tokens} / latency {minutes}"
            "   ·   95% bootstrap intervals",
            color="#3A4848",
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200, bbox_inches="tight")
        plt.close(fig)
    covered.to_csv(output.with_suffix(".csv"), index=False)
    if other is not None:
        coverage(other, frame).to_csv(output.with_suffix(".sft.csv"), index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", help="Local export root, CSV, or hf://buckets/ prefix")
    parser.add_argument("--sft", help="Second export for a three-panel comparison")
    parser.add_argument("--benchmarks", type=Path, default=MANIFEST)
    parser.add_argument(
        "--benchmark", help="Default to exports/<benchmark>/base and the manifest title"
    )
    parser.add_argument("--title", help="Benchmark and checkpoint labels")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    vote_enabled = None
    if args.benchmark:
        bench = manifest(args.benchmarks)["benchmarks"].get(args.benchmark)
        if not bench:
            parser.error("Unknown benchmark")
        vote_enabled = bench.get("vote", True)
        args.source = args.source or Path("exports") / args.benchmark / "base"
        args.title = args.title or bench.get("title", args.benchmark)
    if not args.source or not args.title:
        parser.error("Supply a source and --title, or use --benchmark")
    render(
        load(args.source, vote_enabled=vote_enabled),
        load(args.sft, vote_enabled=vote_enabled) if args.sft else None,
        args.output,
        args.title,
    )


if __name__ == "__main__":
    main()
