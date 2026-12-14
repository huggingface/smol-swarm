"""Read task lists from revision-pinned Hub subsets."""

from huggingface_hub import hf_hub_download

from smol_swarm import rows


def selectors(benchmark):
    tasks = []
    for subset in benchmark["subsets"]:
        path = hf_hub_download(
            benchmark["repo"],
            f"subsets/{subset}_tasks.jsonl",
            repo_type="dataset",
            revision=benchmark["revision"],
        )
        tasks.extend(row["task"] for row in rows(path))
    if len(tasks) != benchmark["count"] or len(set(tasks)) != len(tasks):
        raise ValueError(f"Unexpected task list in {benchmark['repo']}")
    return tasks
