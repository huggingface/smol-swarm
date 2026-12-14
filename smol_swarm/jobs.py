"""Run a fixed Legion cell on an existing HF Jobs controller and export its Trials."""

import os
import subprocess
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import yaml
from legion import export
from legion.client import Client
from legion.harbor.spec import Spec, compile_spec


def validate(cell):
    """Use the launcher's compiler, with an offline task manifest for preflight."""
    spec = Spec.model_validate(cell)
    if spec.compute.kind != "hf-jobs" or spec.environment.backend != "hf-sandbox":
        raise ValueError("Expected HF Jobs and HF Sandbox")
    return compile_spec(spec, {"name": spec.task.selector, "revision": spec.task.revision})


def wait_for_trials(client, name, deadline):
    """Wait through auto-release and the final worker sync."""
    while time.monotonic() < deadline:
        state = client.swarm(name)
        release = state["status"].get("released")
        if release and not any(w["job_id"] for w in client.workers(name)):
            if release.get("reason") != "idle" or release.get("unsynced"):
                raise RuntimeError(f"{name} did not finish cleanly")
            if state["spec"].get("selector"):
                client.finalize_selection(name, turn_timeout="6m")
            return state["spec"]
        time.sleep(15)
    raise TimeoutError(name)


def run_cell(cell, output, destination, *, timeout=10800):
    """Launch once, retain redacted exports, and release only this cell's compute."""
    controller = urlsplit(os.getenv("LEGION_URL", ""))
    if controller.scheme != "https" or not (controller.hostname or "").endswith(".hf.jobs"):
        raise ValueError("Set LEGION_URL to the deployed HF Jobs controller")
    if (
        "JUDGE_API_KEY" in cell["task"].get("secrets", [])
        and os.getenv("JUDGE_BASE_URL") != "https://router.huggingface.co/v1"
    ):
        raise ValueError("Deploy and run with JUDGE_BASE_URL=https://router.huggingface.co/v1")
    if output.exists():
        raise FileExistsError(output)
    name = "smol-" + uuid4().hex[:16]
    cell = deepcopy(cell)
    cell["name"] = name
    if cell.get("resources"):
        cell["resources"]["message_board"]["space_id"] = (
            cell["bucket_id"].split("/")[0] + "/" + name
        )
    validate(cell)
    client = Client()
    print(f"Launching {name} for {cell['task']['selector']} ({cell['mode']})", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        path = temp / "spec.yaml"
        path.write_text(yaml.safe_dump(cell))
        try:
            subprocess.run(["legion", "launch", str(path)], check=True)
            spec = wait_for_trials(client, name, time.monotonic() + timeout)
            bucket = export.Bucket("hf://buckets/" + cell["bucket_id"])
            source = bucket.fetch(name, temp)
            # A shared controller checkpoints by network group, not by swarm.
            source.spec = spec
            records = export.export([source], output, export.Secrets())
            if len({r["agent"] for r in records if r.get("trial")}) != cell["agents"]["count"]:
                raise ValueError(f"Incomplete export for {name}")
        finally:
            if any(s["swarm"] == name for s in client.swarms()):
                client.delete(name)
            else:
                client.stop_servers(name)
    subprocess.run(["hf", "buckets", "sync", str(output), destination], check=True)
