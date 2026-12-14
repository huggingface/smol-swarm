"""Read task lists from revision-pinned Hub subsets."""

import yaml
from huggingface_hub import hf_hub_download

from smol_swarm import MANIFEST, rows


def manifest(path=MANIFEST):
    data = yaml.safe_load(path.read_text())
    if ("model" in data or "revision" in data) and not all(
        isinstance(data.get(key), str) and data[key].strip() for key in ("model", "revision")
    ):
        raise ValueError("Set both model and revision in the benchmark manifest, or omit both")
    for name, benchmark in data["benchmarks"].items():
        check_task(name)
        if not isinstance(benchmark.get("vote", True), bool):
            raise TypeError(f"{name}: vote must be true or false")
    return data


def selectors(benchmark):
    if not all(isinstance(benchmark.get(key, []), list) for key in ("tasks", "subsets")):
        raise ValueError("tasks and subsets must be lists")
    tasks = list(benchmark.get("tasks", []))
    for subset in benchmark.get("subsets", []):
        path = hf_hub_download(
            benchmark["repo"],
            f"subsets/{subset}_tasks.jsonl",
            repo_type="dataset",
            revision=benchmark["revision"],
        )
        tasks.extend(row["task"] for row in rows(path))
    if (
        not tasks
        or len(tasks) != benchmark.get("count", len(tasks))
        or len(set(tasks)) != len(tasks)
    ):
        raise ValueError(f"Unexpected task list in {benchmark['repo']}")
    return [check_task(task) for task in tasks]


def check_task(task):
    """A selector also becomes a directory and a Bucket path component."""
    if (
        not isinstance(task, str)
        or not task
        or task in (".", "..")
        or "/" in task
        or "\\" in task
        or task.startswith(".partial-")
    ):
        raise ValueError(f"Invalid task selector: {task!r}")
    return task
