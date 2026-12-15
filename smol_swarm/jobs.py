"""Run a fixed Legion cell on an existing HF Jobs controller and export its Trials."""

import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import yaml
from filelock import FileLock, Timeout
from huggingface_hub import HfApi
from huggingface_hub.errors import BucketNotFoundError
from legion import export, voting
from legion.buckets import validate_bucket_id
from legion.client import Client, ClientError
from legion.harbor.spec import Agents, Spec, compile_spec

from smol_swarm import hub_id, rows

logger = logging.getLogger(__name__)


def resolve_bucket(target, owner, *, prefix=None):
    """Resolve a bucket ID or URL. Only evaluation exports accept a path prefix."""
    if target.startswith("hf://buckets/"):
        parts = target.removeprefix("hf://buckets/").rstrip("/").split("/", 2)
        if len(parts) < 2:
            raise ValueError("Expected hf://buckets/owner/name")
        target = "/".join(parts[:2])
        if len(parts) == 3:
            if prefix is None:
                raise ValueError("Expected a bucket without a path prefix")
            prefix = parts[2]
    return validate_bucket_id(hub_id(target, owner)), prefix


def resolve_targets(cell, owner, *, export_prefix=None):
    """Qualify Hub targets before Legion validation and return the export prefix."""
    cell["namespace"] = owner
    cell["task"]["repo"] = hub_id(cell["task"]["repo"], owner)
    cell["bucket_id"], prefix = resolve_bucket(cell["bucket_id"], owner, prefix=export_prefix)
    roles = cell.get("agents", {}).get("roles") or {}
    # Resolve roles before the shared model. A role can change endpoints but inherit the name.
    for block in [*roles.values(), cell]:
        inference = block.get("inference")
        model = block.get("model")
        if inference is None:
            inference = cell.get("inference") or {}
        else:
            model = model or cell.get("model")
        if model:
            # Legion defaults to hf_router. Only external URLs use arbitrary served names.
            block["model"] = model if inference.get("urls") else hub_id(model, owner)
    board = (cell.get("resources") or {}).get("message_board") or {}
    if board.get("space_id"):
        board["space_id"] = hub_id(board["space_id"], owner)
    return prefix


def resolve_paths(cell, path):
    """Preserve paths relative to a Legion YAML when launching from a temporary directory."""

    def resolve(block, *fields):
        for field in fields:
            if block.get(field):
                block[field] = str((path.parent / Path(block[field]).expanduser()).resolve())

    resolve(cell, "team_file", "tools_dir", "resources_dir")
    roles = cell.get("agents", {}).get("roles") or {}
    for block in [cell, *roles.values()]:
        resolve(block, "role_file")
        loop = block.get("loop") or {}
        for prompt in [loop, loop.get("final") or {}]:
            if prompt.get("prompt_file"):
                source = path.parent / Path(prompt.pop("prompt_file")).expanduser()
                prompt["prompt"] = source.read_text()


def validate_eval_team(cell):
    """Keep team state private to the cell and all arms on the same checkpoint."""
    board = (cell.get("resources") or {}).get("message_board") or {}
    if board.get("url"):
        raise ValueError(
            "Evaluation requires a fresh board per cell. Remove resources.message_board.url"
        )
    for name, role in (cell.get("agents", {}).get("roles") or {}).items():
        if role.get("model") is not None or role.get("inference") is not None:
            raise ValueError(
                f"Remove model and inference overrides from agents.roles.{name} for evaluation"
            )


def validate(cell):
    """Use the launcher's compiler, with an offline task manifest for preflight."""
    spec = Spec.model_validate(cell)
    if spec.compute.kind != "hf-jobs" or any(
        spec.backend_of(role) != "hf-sandbox" for role in spec.roles().values()
    ):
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


def runtime_bucket(owner):
    """Keep controller credentials and raw worker state out of published exports."""
    bucket, _ = resolve_bucket(os.getenv("LEGION_STATE_BUCKET") or "jobs-artifacts", owner)
    if not HfApi().bucket_info(bucket).private:
        raise ValueError("Legion credentials require access-controlled runtime storage")
    return bucket


class ControllerBusy(RuntimeError):
    """Legion reserves type names across all swarms on a controller."""


def busy_message(swarms):
    names = ", ".join(s["swarm"] for s in swarms)
    detail = (
        f"Registered swarms: {names}. Use 'legion stop NAME --delete' only for a confirmed stale swarm."
        if names
        else "Another local launcher holds the lock."
    )
    return f"Controller busy. {detail} Use a separate LEGION_URL and network group for each concurrent run."


def delete_swarm(client, name):
    """DELETE starts a drain. The type stays reserved until the swarm disappears."""
    client.delete(name)
    deadline = time.monotonic() + 600
    while True:
        try:
            if not any(s["swarm"] == name for s in client.swarms()):
                return
        except ClientError as error:
            logger.warning(
                "Could not poll deletion of %s (%s). Retrying",
                name,
                error.status or "connection error",
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            # Keep the paid export. The next launch will still refuse a busy controller.
            logger.warning(
                "Could not confirm deletion of %s after 10 minutes. Check legion status %s",
                name,
                name,
            )
            return
        time.sleep(min(5, remaining))


def launch(cell, output, timeout):
    """Launch once, retain redacted exports, and release only this cell's compute."""
    controller = urlsplit(os.getenv("LEGION_URL", ""))
    if controller.scheme != "https" or not (controller.hostname or "").endswith(".hf.jobs"):
        raise ValueError("Set LEGION_URL to the deployed HF Jobs controller")
    if (
        "JUDGE_API_KEY" in cell["task"].get("secrets", [])
        and os.getenv("JUDGE_BASE_URL") != "https://router.huggingface.co/v1"
    ):
        raise ValueError("Deploy and run with JUDGE_BASE_URL=https://router.huggingface.co/v1")
    # Keep simultaneous local launchers out of the gap before registration.
    # Other hosts must deploy their own controller and network group.
    key = hashlib.sha256(controller.hostname.encode()).hexdigest()
    lock_dir = Path.home() / ".cache/smol-swarm"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(lock_dir / f"{key}.lock", timeout=0)
    client = Client()
    try:
        lock.acquire()
    except Timeout:
        try:
            swarms = client.swarms()
        except ClientError:
            swarms = []
        raise ControllerBusy(busy_message(swarms)) from None
    try:
        if swarms := client.swarms():
            raise ControllerBusy(busy_message(swarms))
        launch_isolated(client, cell, output, timeout)
    finally:
        lock.release()


def launch_isolated(client, cell, output, timeout):
    name = "smol-" + uuid4().hex[:16]
    cell = deepcopy(cell)
    cell["name"] = name
    board = None
    resources = cell.get("resources") or {}
    if "message_board" in resources and not (resources["message_board"] or {}).get("url"):
        # Honor an explicit Space owner while keeping every board disposable and unique.
        space = (resources["message_board"] or {}).get("space_id") or ""
        board_owner = space.split("/")[0] if "/" in space else cell["namespace"]
        board = f"{board_owner}/{name}"
        check_board_available(board)
        cell["resources"]["message_board"] = {
            **(cell["resources"]["message_board"] or {}),
            "space_id": board,
        }
    validate(cell)
    # Legion writes live sessions to bucket_id before the export scrubber runs.
    public_bucket = cell["bucket_id"]
    cell["bucket_id"] = runtime_bucket(cell["namespace"])
    HfApi().create_bucket(public_bucket, visibility="public", exist_ok=True)
    print(f"Launching {name} for {cell['task']['selector']} ({cell['mode']})", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        path = temp / "spec.yaml"
        path.write_text(yaml.safe_dump(cell))
        if board:
            print(f"Temporary board {board}", flush=True)
        try:
            subprocess.run(["legion", "launch", str(path)], check=True)
            spec = wait_for_trials(client, name, time.monotonic() + timeout)
            bucket = export.Bucket("hf://buckets/" + cell["bucket_id"])
            source = bucket.fetch(name, temp)
            # A shared controller checkpoints by network group, not by swarm.
            source.spec = spec
            export.export([source], output, export.Secrets())
        finally:
            try:
                if any(s["swarm"] == name for s in client.swarms()):
                    delete_swarm(client, name)
                else:
                    client.stop_servers(name)
            except ClientError as error:
                # A failed teardown must not discard a completed export or mask a launch error.
                logger.warning(
                    "Controller cleanup failed (%s). Check legion status %s",
                    error.status or "connection error",
                    name,
                )
            finally:
                if board:
                    try:
                        remove_board(board)
                    except Exception as error:  # noqa: BLE001 - preserve the original launch error
                        logger.warning(
                            "Check board %s and its replica after cleanup failed (%s)",
                            board,
                            type(error).__name__,
                        )


def check_board_available(board):
    """Refuse to reuse a Space or snapshot bucket that predates this random cell ID."""
    api = HfApi()
    if api.repo_exists(board, repo_type="space"):
        raise FileExistsError(board)
    try:
        api.bucket_info(board + "-bucket")
    except BucketNotFoundError:
        return
    raise FileExistsError(board + "-bucket")


def remove_board(board):
    """Remove only the temporary Space and its verified, dedicated replica."""
    api = HfApi()
    bucket = board + "-bucket"
    replica = api.get_space_variables(board).get("MSGBOARD_REPLICA")
    if (
        not replica
        or replica.value != f"hf://buckets/{bucket}"
        or not api.bucket_info(bucket).private
    ):
        raise ValueError(f"Cannot confirm replica ownership for {board}")
    api.delete_repo(board, repo_type="space")
    api.delete_bucket(bucket)


def agent_count(cell):
    return len(Agents.model_validate(cell.get("agents", {})).roster())


def trials(cell, output):
    """Require one last Trial per planned agent, independent of how it scored."""
    latest = {}
    task = cell["task"]["selector"]
    for row in rows(output / "index.jsonl"):
        if row.get("selected") is False or not row.get("trial"):
            continue
        agent = row["agent"]
        if not agent or row["task"].split("/")[-1] != task or row["mode"] != cell["mode"]:
            raise ValueError(f"Unexpected Trial in {output}")
        if agent not in latest or export.trial_order(row["trial"]) > export.trial_order(
            latest[agent]["trial"]
        ):
            latest[agent] = row
    if len(latest) != agent_count(cell):
        raise ValueError(f"Incomplete {task} export: missing Trial rows")
    return list(latest.values())


def trial_votes(records):
    """Only an agent reaching its own deadline can stand in for a missing grade."""
    votes = []
    timeout = False
    for row in records:
        expired = row.get("exception_type") == "AgentTimeoutError"
        reward = row.get("reward")
        answer = row.get("answer")
        if expired and reward is None:
            # Missing verification counts as a failure but cannot contradict a verified vote.
            answer, reward = None, 0
        if (
            row.get("exception_type") not in (None, "AgentTimeoutError")
            or row.get("agent_outcome") not in (None, "timeout" if expired else "completed")
            or row.get("run_outcome") not in (None, "completed", "timeout")
            or row.get("status") not in (None, "completed")
            or type(reward) not in (int, float)
            or not math.isfinite(reward)
        ):
            raise ValueError(f"Incomplete Trial for {row['agent']}")
        votes.append((answer, reward >= 1))
        timeout |= expired
    if not timeout and any(r.get("run_outcome") == "timeout" for r in records):
        raise ValueError("Incomplete cohort with unexplained timeout")
    return votes, timeout


def score_timeout(arms, expected, records, votes):
    # Legion repeats the cohort total on each Trial. Never sum those copies.
    tokens = (records[0].get("tokens") or {}).get("output")
    selected = records[0].get("selection") or {}
    correct = [ok for _, ok in votes]
    for name in expected:
        metrics = arms.setdefault(name, {})
        metrics["outcome"] = "timeout"
        metrics.setdefault("latency_s", None)
        metrics.setdefault("output_tokens", None)
        if tokens and tokens > 0:
            metrics["output_tokens"] = tokens / len(records) if name == "S1" else tokens
        if name.startswith("Pass@"):
            score = float(any(correct))
        elif name.startswith("Vote@"):
            try:
                score = (
                    voting.vote_score(votes)
                    if all(not ok or voting.canonical(answer) for answer, ok in votes)
                    else None
                )
            except ValueError:
                score = None  # Conflicting verifier rewards.
        elif name.startswith("Select"):
            score = next(
                (
                    float(ok)
                    for row, ok in zip(records, correct, strict=True)
                    if row["agent"] == selected.get("agent")
                    and row["trial"] == selected.get("trial")
                ),
                None,
            )
        else:
            score = sum(correct) / len(records)
        metrics["accuracy"] = score


def checked_arms(cell, output, *, annotate=False, vote_enabled=True):
    """Separate completed attempts with unavailable metrics from broken exports."""
    records = trials(cell, output)
    path = output / "summary.json"
    summary = json.loads(path.read_text())
    tasks = summary.get("per_task") or []
    task = cell["task"]["selector"]
    if len(tasks) != 1 or tasks[0]["task"].split("/")[-1] != task:
        raise ValueError(f"Expected exactly one summary for {task} in {output}")
    arms = tasks[0]["arms"]
    count = agent_count(cell)
    mode = cell["mode"]
    vote = f"Vote@{count}"
    expected = {
        "team": [f"Team@{count}", f"Select(Team@{count})"],
        "parallel": ["S1", f"Pass@{count}", vote, f"Select@{count}"],
        "serial": ["serial"],
    }[mode]
    if not records[0].get("selector_configured") and not (cell.get("selector") or {}).get(
        "enabled"
    ):
        expected = [arm for arm in expected if not arm.startswith("Select")]
    if mode == "parallel":
        # Keep Legion's original evidence available if a later analysis enables voting.
        summary["vote_enabled"] = vote_enabled
        if not vote_enabled:
            expected.remove(vote)
    votes, timeout = trial_votes(records)
    if timeout:
        score_timeout(arms, expected, records, votes)
    elif mode == "parallel" and vote_enabled:
        if not any(voting.canonical(a) for a, _ in votes):
            missing = any(ok for _, ok in votes)
            arms[vote] = {
                **arms[f"Pass@{count}"],
                "accuracy": None if missing else 0.0,
                "outcome": "unextractable_vote" if missing else "no_answer",
            }
        elif vote in arms and arms[vote].get("accuracy") is None:
            try:
                voting.vote_score(votes)
            except ValueError:
                arms[vote]["outcome"] = "contradictory_vote"
            else:
                arms[vote]["outcome"] = "unextractable_vote"
    for arm in expected:
        metrics = arms.get(arm, {})
        for field in ("accuracy", "latency_s", "output_tokens"):
            value = metrics.get(field)
            if value is None and (
                timeout
                or (
                    arm.startswith("Vote@")
                    and field == "accuracy"
                    and metrics.get("outcome") in ("contradictory_vote", "unextractable_vote")
                )
            ):
                continue
            if (
                type(value) not in (float, int)
                or not math.isfinite(value)
                or not (0 <= value <= 1 if field == "accuracy" else value > 0)
            ):
                raise ValueError(f"Incomplete {task} export for {arm}: invalid {field}")
    if annotate and (mode == "parallel" or timeout):
        updated = json.dumps(summary, indent=2)
        if path.read_text() != updated:
            with tempfile.TemporaryDirectory(dir=output) as directory:
                staged = Path(directory) / path.name
                staged.write_text(updated)
                staged.replace(path)
    return {name: arms[name] for name in expected}


def record_budget(path, tokens, team_budget):
    ratio = tokens / team_budget if tokens is not None else None
    (path / "budget.json").write_text(
        json.dumps(
            {
                "team_output_tokens": team_budget,
                "serial_output_tokens": tokens,
                "serial_to_team_ratio": ratio,
            },
            indent=2,
        )
    )
    if ratio is None:
        logger.warning("%s serial usage unavailable", path)
    elif not 0.9 <= ratio <= 1.1:
        logger.warning("%s serial used %.1f%% of the team token budget", path, 100 * ratio)


def check_config(path, config, export_dir):
    saved = json.loads(path.read_text())
    if "vote" in config and "vote" not in saved:
        # Older exports only recorded the voting policy in the parallel summary.
        summary = export_dir / "summary.json"
        if summary.is_file():
            saved["vote"] = json.loads(summary.read_text()).get("vote_enabled", True)
    if saved != config:
        raise ValueError(f"Configuration changed for {path.parent}")


def run_cell(
    cell,
    output,
    destination,
    *,
    timeout=10800,
    resume=False,
    team_budget=None,
    evaluation=True,
    vote_enabled=True,
):
    """Retain staged attempts across sync failures. Publish the local directory after sync."""
    config = cell
    if evaluation and cell["mode"] == "parallel":
        config = {**cell, "vote": vote_enabled}
    marker = output / "cell.json"
    pending = output.with_name(f".partial-{output.name}-sync")
    work = pending / "export"
    if pending.is_dir() and not work.exists():
        # A crash after the final rename can leave just the staging metadata.
        shutil.rmtree(pending)
    if not resume and (output.exists() or pending.exists()):
        raise FileExistsError(output)
    if output.exists():
        if marker.is_file():
            check_config(marker, config, output)
            try:
                if evaluation:
                    return checked_arms(cell, output, vote_enabled=vote_enabled)
                trials(cell, output)
                return {}
            except (FileNotFoundError, ValueError, KeyError) as error:
                logger.warning("Invalid evidence in %s (%s)", output, type(error).__name__)
        partial = output.with_name(f".partial-{output.name}-{uuid4().hex}")
        output.rename(partial)
        logger.warning("Moved incomplete export to %s", partial)
    output.parent.mkdir(parents=True, exist_ok=True)
    if pending.exists():
        check_config(pending / "config.json", config, work)
        arms = (
            checked_arms(cell, work, annotate=True, vote_enabled=vote_enabled) if evaluation else {}
        )
    else:
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".partial-") as staging:
            staged = Path(staging)
            export_dir = staged / "export"
            launch(cell, export_dir, timeout)
            if evaluation:
                arms = checked_arms(cell, export_dir, annotate=True, vote_enabled=vote_enabled)
                if team_budget is not None:
                    record_budget(export_dir, arms["serial"]["output_tokens"], team_budget)
            else:
                trials(cell, export_dir)
                arms = {}
            (staged / "config.json").write_text(json.dumps(config))
            staged.rename(pending)
    (work / "cell.json").write_text(json.dumps(config, indent=2))
    subprocess.run(["hf", "buckets", "sync", str(work), destination], check=True)
    work.rename(output)
    shutil.rmtree(pending)
    return arms
