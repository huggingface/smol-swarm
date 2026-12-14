"""Plot same-checkpoint compute and latency, or compare aligned Base and SFT runs."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, NullLocator, StrMethodFormatter

METHODS = {
    "S1": ("S1", "#1C1817", "o"),
    "Team@4": ("Team of 4", "#963022", "o"),
    "Select@4": ("Select@4", "#3366AD", "s"),
    "serial": ("Serial solo S4", "#CB9232", "D"),
    "Vote@4": ("Vote@4", "#2A7B6F", "^"),
    "Pass@4": ("Pass@4", "#5B6B70", "v"),
}
METRICS = {
    "accuracy": "Accuracy (%)",
    "tokens": "Output tokens (k)",
    "minutes": "Derived latency (min)",
}


def load(source):
    """Read Legion per-task summaries, a bucket prefix, or a previously saved CSV."""
    if str(source).startswith("hf://buckets/"):
        with tempfile.TemporaryDirectory() as cache:
            subprocess.run(
                ["hf", "buckets", "sync", str(source), cache, "--include", "**/summary.json"],
                check=True,
            )
            return load(cache)
    path = Path(source)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    records = []
    rates = set()
    for file in sorted(path.rglob("summary.json")):
        doc = json.loads(file.read_text())
        if "per_task" not in doc:
            continue
        rates.add(json.dumps(doc["rates"], sort_keys=True))
        for row in doc["per_task"]:
            for method, values in row["arms"].items():
                if method not in METHODS:
                    continue
                if any(values.get(k) is None for k in ("accuracy", "latency_s", "output_tokens")):
                    raise ValueError(f"Incomplete evidence for {method} in {file}")
                records.append(
                    {
                        "task": row["task"],
                        "method": method,
                        "accuracy": 100 * values["accuracy"],
                        "tokens": values["output_tokens"] / 1000,
                        "minutes": values["latency_s"] / 60,
                        "rates": next(iter(rates)),
                    }
                )
    if not records or len(rates) != 1:
        raise ValueError("Need nonempty Legion summaries at one pair of replay rates")
    return pd.DataFrame(records)


def aggregate(frame):
    """Bootstrap tasks, keeping the same problem set for every method."""
    if frame.empty or frame.duplicated(["method", "task"]).any() or frame.rates.nunique() != 1:
        raise ValueError("Use a single benchmark and checkpoint at common replay rates")
    result = {}
    for key in METHODS:
        group = frame[frame.method == key].sort_values("task")
        if len(group) != frame.task.nunique():
            raise ValueError(f"Unaligned or missing tasks for {key}")
        values = group[list(METRICS)].to_numpy()
        if not np.isfinite(values).all() or (values[:, 1:] <= 0).any():
            raise ValueError("Invalid or missing token/latency measurements")
        rng = np.random.default_rng(42)
        samples = rng.integers(len(group), size=(2000, len(group)))
        mean = values.mean(axis=0)
        lo, hi = np.percentile(values[samples].mean(axis=1), [2.5, 97.5], axis=0)
        result[key] = dict(zip(METRICS, zip(mean, mean - lo, hi - mean, strict=True), strict=True))
    return result


def budget_plot(stats):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    fig.subplots_adjust(top=0.70, bottom=0.22, left=0.07, right=0.97, wspace=0.10)
    s1 = stats["S1"]
    team = stats["Team@4"]
    left.set_ylabel("Accuracy (%)")
    left.set_xlabel("Mean output tokens (k)")
    left.set_xlim(left=0, right=max(m["tokens"][0] for m in stats.values()) * 1.18)
    unit = s1["tokens"][0]
    top = left.secondary_xaxis("top", functions=(lambda x: x / unit, lambda x: x * unit))
    top.set_xlabel("Solo-equivalent budget")
    top.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    left.axvline(team["tokens"][0], color="#963022", ls=":", alpha=0.55)
    right.set_xscale("log")
    right.set_xlabel("Derived critical-path latency (min)")
    right.xaxis.set_minor_locator(NullLocator())
    for method, (label, color, marker) in METHODS.items():
        item = stats[method]
        y, low, high = item["accuracy"]
        for ax, metric in ((left, "tokens"), (right, "minutes")):
            if ax is right and method in {"Vote@4", "Pass@4"}:
                continue
            x = item[metric][0]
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
                ms=9 if method == "Team@4" else 7,
                zorder=4,
            )
    ratio = stats["serial"]["minutes"][0] / team["minutes"][0]
    if ratio > 1.05:
        right.set_title(f"Team of 4 is {ratio:.1f}× faster than serial solo", pad=34, size=11)
    right.margins(x=0.22)
    lo, hi = right.get_xlim()
    right.set_xticks(np.geomspace(lo, hi, 5))
    right.xaxis.set_major_formatter(StrMethodFormatter("{x:.2g}"))
    right.text(
        0.04, 1.06, "← Faster, higher accuracy ↑", transform=right.transAxes, color="#506060"
    )
    fig.legend(*left.get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False)
    return (
        fig,
        f"Team of 4 scores {team['accuracy'][0]:.1f}% at {team['tokens'][0]:.1f}k output tokens",
    )


def compare_plot(base, sft):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.5))
    fig.subplots_adjust(top=0.73, bottom=0.26, wspace=0.28)
    positions = np.arange(len(METHODS))
    for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
        for offset, stats, name, color in (
            (-0.2, base, "Base", "#8B9999"),
            (0.2, sft, "SFT", "#008E90"),
        ):
            mean, lo, hi = np.array([stats[key][metric] for key in METHODS]).T
            ax.bar(
                positions + offset,
                mean,
                width=0.38,
                yerr=[lo, hi],
                capsize=2,
                color=color,
                label=name,
            )
        ax.set_xticks(positions, [v[0] for v in METHODS.values()], rotation=40, ha="right")
        ax.set_title(label, loc="left", size=11, weight="bold")
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.57), ncol=2)
    return fig, (
        f"Team of 4 accuracy   {base['Team@4']['accuracy'][0]:.1f}% Base   ·   "
        f"{sft['Team@4']['accuracy'][0]:.1f}% SFT"
    )


def render(frame, other, output, title):
    stats = aggregate(frame)
    if other is not None and (
        set(frame.task) != set(other.task) or set(frame.rates) != set(other.rates)
    ):
        raise ValueError("Base and SFT must cover identical tasks at identical replay rates")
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
            budget_plot(stats) if other is None else compare_plot(stats, aggregate(other))
        )
        fig.text(0.07, 0.91, headline, weight="bold", size=16)
        fig.text(
            0.07,
            0.85,
            f"{title}   ·   {frame.task.nunique()} tasks   ·   95% task bootstrap intervals",
            color="#3A4848",
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200, bbox_inches="tight")
        plt.close(fig)
    frame.to_csv(output.with_suffix(".csv"), index=False)
    if other is not None:
        other.to_csv(output.with_suffix(".sft.csv"), index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Local export root, CSV, or hf://buckets/ prefix")
    parser.add_argument("--sft", help="Second export for a three-panel comparison")
    parser.add_argument("--title", required=True, help="Benchmark and checkpoint labels")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(load(args.source), load(args.sft) if args.sft else None, args.output, args.title)


if __name__ == "__main__":
    main()
