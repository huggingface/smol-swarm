"""Test real Legion summaries and token matching without submitting any jobs."""

import json
import time
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from huggingface_hub.errors import BucketNotFoundError
from legion import evidence
from legion.harbor.spec import substitute
from legion.models import load_spec_yaml

import smol_swarm
from scripts import run_eval_suite as suite
from scripts.plot_results import aggregate, load, render
from smol_swarm import ROOT, jobs


@pytest.fixture
def team():
    return substitute(
        load_spec_yaml((ROOT / "evaluation/specs/smallmath.yaml").read_text()),
        {"BOARD_SPACE": "test", "HF_NAMESPACE": "alice"},
    )


def cohort(task, tokens, mode="team", failure=None):
    count = 1 if mode == "serial" else 4
    records = [
        {
            "task": task,
            "mode": mode,
            "planned_agents": count,
            "answer": str(agent % 2),
            "latency_s": 60,
            "latency_complete": True,
            "worker_latency_complete": True,
            "agent_latency_s": 45 + agent,
            "selector_configured": mode != "serial",
            "selection": {"agent": "0", "trial": "t1"},
            "selector_output_tokens": 100,
            "selector_input_tokens": 200,
            "exception_type": None,
            "agent": str(agent),
            "trial": "t1",
            "job": "test",
            "reward": agent % 2,
            "tokens": {"output": tokens, "total_input": 1000},
        }
        for agent in range(count)
    ]
    if failure in ("timeout", "no_usage"):
        records[0].update(exception_type="AgentTimeoutError", agent_outcome="timeout")
        for row in records:
            row["run_outcome"] = "timeout"
            if failure == "no_usage":
                row["tokens"] = None
    elif failure == "no_answer":
        for row in records:
            row.update(answer="", reward=0)
    elif failure == "contradictory_vote":
        records[0]["answer"] = records[1]["answer"]
    elif failure == "errored":
        records[0].update(exception_type="VerifierError", agent_outcome="harness_error")
    elif failure == "missing_trial":
        records.pop()
    return records


def summary(task, tokens, mode="team"):
    return evidence.summarize(cohort(task, tokens, mode), draws=10)


def write_export(output, cell, tokens, failure=None):
    records = cohort(cell["task"]["selector"], tokens, cell["mode"], failure)
    smol_swarm.write_rows(output / "index.jsonl", records)
    doc = evidence.summarize(records, draws=10)
    (output / "summary.json").write_text(json.dumps(doc))
    return doc


@pytest.mark.parametrize("tokens,expected", [(6144, 4096), (2024, 1)])
def test_serial_budget(team, tmp_path, tokens, expected):
    task = team["task"]["selector"]
    (tmp_path / "summary.json").write_text(json.dumps(summary(f"smallmath/{task}", tokens)))
    serial = suite.make_arm(team, "serial", tmp_path)
    assert serial["loop"]["while"]["agent_output_tokens"] == expected
    assert "selector" not in serial and serial["agents"]["count"] == 1
    assert jobs.validate(serial).mode == "serial"
    assert jobs.validate(suite.make_arm(team, "parallel")).mode == "parallel"
    assert "resources" in team
    team["task"]["selector"] = "missing"
    with pytest.raises(ValueError, match="missing"):
        suite.make_arm(team, "serial", tmp_path)


def test_stage_order_and_resume(tmp_path, monkeypatch, caplog):
    calls = []

    def fake_run(cell, output, timeout):
        name = cell["task"]["selector"]
        calls.append((cell["mode"], cell["loop"]["while"]["agent_output_tokens"]))
        write_export(output, cell, 1500 if cell["mode"] == "serial" else 3000 + int(name[-1]))

    monkeypatch.setattr(suite, "selectors", lambda bench: ["smallmath-0001", "smallmath-0002"])
    monkeypatch.setattr(jobs, "launch", fake_run)
    shell = Mock()
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=shell))
    args = Namespace(
        output=tmp_path,
        model=None,
        revision=None,
        label="base",
        dry_run=False,
        limit=None,
        resume=True,
    )
    suite.evaluate(args, "smallmath", "alice")
    suite.evaluate(args, "smallmath", "alice")
    assert calls == [("team", 49152)] * 2 + [("parallel", 49152)] * 2 + [
        ("serial", 953),
        ("serial", 954),
    ]
    assert shell.call_count == 6
    assert shell.call_args.args[0][-1].startswith(
        "hf://buckets/alice/smol-swarm-evals/smallmath/base/"
    )
    budget = tmp_path / "smallmath/base/smallmath-0001/serial/budget.json"
    assert json.loads(budget.read_text())["serial_to_team_ratio"] == pytest.approx(1500 / 3001)
    assert "serial used 50.0%" in caplog.text
    args.revision = "changed"
    with pytest.raises(ValueError, match="Configuration changed"):
        suite.evaluate(args, "smallmath", "alice")


def test_wait_and_selection():
    client = Mock()
    release = {"reason": "idle"}
    client.swarm.return_value = {
        "status": {"released": release},
        "spec": {"selector": {"enabled": True}},
    }
    client.workers.return_value = []
    jobs.wait_for_trials(client, "test", time.monotonic() + 60)
    client.finalize_selection.assert_called_once()
    release["unsynced"] = {"agent": "error"}
    with pytest.raises(RuntimeError, match="cleanly"):
        jobs.wait_for_trials(client, "test", time.monotonic() + 60)
    with pytest.raises(TimeoutError):
        jobs.wait_for_trials(client, "test", 0)


@pytest.fixture
def hub(monkeypatch):
    api = Mock()

    def info(name):
        if name.endswith("-bucket"):
            raise BucketNotFoundError("missing", response=Mock(headers={}))
        return SimpleNamespace(private=name == "alice/jobs-artifacts")

    api.bucket_info.side_effect = info
    api.repo_exists.return_value = False
    monkeypatch.delenv("LEGION_STATE_BUCKET", raising=False)
    monkeypatch.setattr(jobs, "HfApi", lambda: api)
    return api


def test_runtime_separate_from_exports(hub, monkeypatch):
    assert jobs.runtime_bucket("alice") == "alice/jobs-artifacts"
    monkeypatch.setenv("LEGION_STATE_BUCKET", "alice/public")
    with pytest.raises(ValueError, match="credentials"):
        jobs.runtime_bucket("alice")


def test_release_on_error(monkeypatch, team, tmp_path, hub, caplog):
    client = Mock()
    client.swarms.side_effect = lambda: [{"swarm": client.swarm.call_args.args[0]}]
    client.swarm.side_effect = RuntimeError("controller failure")
    monkeypatch.setenv("LEGION_URL", "https://test--7860.hf.jobs")
    monkeypatch.setattr(jobs, "Client", lambda: client)
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=Mock()))

    def cleanup(board):
        client.delete.assert_called_once()
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(jobs, "remove_board", cleanup)
    with pytest.raises(RuntimeError, match="controller failure"):
        jobs.run_cell(team, tmp_path / "out", "hf://buckets/alice/test")
    client.delete.assert_called_once_with(client.swarm.call_args.args[0])
    assert hub.repo_exists.call_args.args[0] in caplog.text


def test_namespace(monkeypatch):
    monkeypatch.delenv("HF_NAMESPACE", raising=False)
    monkeypatch.setattr("huggingface_hub.whoami", lambda: {"name": "alice"})
    assert smol_swarm.namespace(True) == "your-username"
    assert smol_swarm.namespace() == "alice"
    monkeypatch.setenv("HF_NAMESPACE", "me")
    assert smol_swarm.namespace() == "me"


def test_both_figures(tmp_path):
    for i in range(5):
        for mode in ("team", "parallel", "serial"):
            root = tmp_path / f"problem-{i}" / mode
            root.mkdir(parents=True)
            data = summary(f"problem-{i}", 1000 * (i + 1), mode)
            (root / "summary.json").write_text(json.dumps(data))
    frame = load(tmp_path)
    assert aggregate(frame)["S1"]["accuracy"][0] == 50
    render(frame, None, tmp_path / "budget.png", "Fixture")
    render(frame, load(tmp_path / "budget.csv"), tmp_path / "compare.png", "Fixture")
    for name in ("budget", "compare"):
        assert (tmp_path / f"{name}.png").stat().st_size > 5000
    with pytest.raises(ValueError, match="missing"):
        aggregate(frame.iloc[1:])
    with pytest.raises(ValueError, match="identical"):
        render(frame, frame[frame.task != "problem-0"], tmp_path / "fail.png", "Fixture")


def test_export_uses_controller_metadata(monkeypatch, team, tmp_path, hub):
    client = Mock()
    client.swarms.return_value = []
    monkeypatch.setenv("LEGION_URL", "https://test--7860.hf.jobs")
    monkeypatch.setattr(jobs, "Client", lambda: client)
    monkeypatch.setattr(jobs, "wait_for_trials", lambda *_: {"mode": "team"})
    shell = Mock()
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=shell))
    bucket = Mock()
    monkeypatch.setattr(jobs.export, "Bucket", lambda *_: bucket)

    def export(sources, output, secrets):
        write_export(output, team, 3000)

    exporter = Mock(side_effect=export)

    def variables(board):
        hub.bucket_info.side_effect = lambda name: SimpleNamespace(
            private=name == board + "-bucket"
        )
        return {"MSGBOARD_REPLICA": SimpleNamespace(value=f"hf://buckets/{board}-bucket")}

    hub.get_space_variables.side_effect = variables
    monkeypatch.setattr(jobs.export, "export", exporter)
    destination = "hf://buckets/alice/smol-swarm-evals/smallmath/base"
    jobs.run_cell(team, tmp_path / "out", destination)
    hub.create_bucket.assert_called_once_with(
        "alice/smol-swarm-evals", visibility="public", exist_ok=True
    )
    assert exporter.call_args.args[0][0].spec == {"mode": "team"}
    assert shell.call_args_list[0].args[0][:2] == ["legion", "launch"]
    assert shell.call_args.args[0][:3] == ["hf", "buckets", "sync"]
    assert shell.call_args.args[0][-1] == destination
    board = hub.repo_exists.call_args.args[0]
    hub.delete_repo.assert_called_once_with(board, repo_type="space")
    hub.delete_bucket.assert_called_once_with(board + "-bucket")


@pytest.mark.parametrize("mode", ["team", "parallel", "serial"])
@pytest.mark.parametrize(
    "failure", ["errored", "missing_trial", "missing_arm", "accuracy", "latency_s", "output_tokens"]
)
def test_incomplete_cell(team, tmp_path, monkeypatch, mode, failure):
    cell = suite.make_arm(team, mode)

    def launch(cell, output, timeout):
        doc = write_export(output, cell, 4100, failure)
        if failure == "missing_trial":
            return
        arms = doc["per_task"][0]["arms"]
        if failure == "missing_arm":
            arms.popitem()
        elif failure != "errored":
            next(iter(arms.values()))[failure] = None
        (output / "summary.json").write_text(json.dumps(doc))

    monkeypatch.setattr(jobs, "launch", launch)
    sync = Mock()
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=sync))
    with pytest.raises(ValueError, match="Incomplete"):
        jobs.run_cell(cell, tmp_path / mode, "destination")
    assert not (tmp_path / mode / "cell.json").exists()
    sync.assert_not_called()


@pytest.mark.parametrize("marked", [False, True])
def test_resume_failed_sync(team, tmp_path, monkeypatch, marked):
    output = tmp_path / "out"
    output.mkdir()
    (output / "summary.json").write_text("{}")
    if marked:
        (output / "cell.json").write_text(json.dumps(team))

    def launch(cell, work, timeout):
        write_export(work, cell, 4100, "timeout")

    def sync(command, check):
        assert not (output / "cell.json").exists()
        assert not (Path(command[-2]) / "cell.json").exists()
        if shell.call_count == 1:
            raise OSError("interrupted")

    shell = Mock(side_effect=sync)
    launch = Mock(side_effect=launch)
    monkeypatch.setattr(jobs, "launch", launch)
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=shell))
    with pytest.raises(OSError, match="interrupted"):
        jobs.run_cell(team, output, "destination", resume=True)
    assert not (output / "cell.json").exists()
    for _ in range(2):
        jobs.run_cell(team, output, "destination", resume=True)
    assert shell.call_count == 2
    launch.assert_called_once()
    assert json.loads((output / "cell.json").read_text()) == team
    assert len(list(tmp_path.glob(".partial-*"))) == 1


def test_board_ownership(hub):
    hub.repo_exists.return_value = True
    with pytest.raises(FileExistsError):
        jobs.check_board_available("alice/existing")
    hub.get_space_variables.return_value = {
        "MSGBOARD_REPLICA": SimpleNamespace(value="hf://buckets/alice/unrelated")
    }
    with pytest.raises(ValueError, match="ownership"):
        jobs.remove_board("alice/existing")
    hub.delete_repo.assert_not_called()
    hub.delete_bucket.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "outcome", "arm"),
    [
        ("parallel", "no_answer", "Vote@4"),
        ("parallel", "contradictory_vote", "Vote@4"),
        ("team", "timeout", "Team@4"),
        ("serial", "timeout", "serial"),
        ("parallel", "timeout", "Pass@4"),
        ("team", "no_usage", "Team@4"),
    ],
)
def test_scored_failures_are_final(tmp_path, monkeypatch, mode, outcome, arm):
    calls = []

    def launch(cell, output, timeout):
        task = cell["task"]["selector"]
        calls.append((task, cell["mode"]))
        failure = outcome if task == "hard" and cell["mode"] == mode else None
        doc = write_export(output, cell, 4100, failure)
        if failure == "missing_trial":
            return
        if failure == "no_answer":
            assert "Vote@4" not in doc["per_task"][0]["arms"]
        elif failure:
            assert doc["per_task"][0]["arms"][arm]["accuracy"] is None

    monkeypatch.setattr(jobs, "launch", launch)
    monkeypatch.setattr(suite, "selectors", lambda bench: ["hard", "next"])
    shell = Mock()
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=shell))
    args = Namespace(
        output=tmp_path,
        model=None,
        revision=None,
        label="base",
        dry_run=False,
        limit=None,
        resume=True,
    )
    suite.evaluate(args, "smallmath", "alice")
    suite.evaluate(args, "smallmath", "alice")
    assert len(calls) == len(set(calls)) == shell.call_count == (5 if outcome == "no_usage" else 6)
    root = tmp_path / "smallmath/base"
    assert (root / "hard" / mode / "cell.json").is_file()
    frame = load(root)
    row = frame[(frame.task == "hard") & (frame.method == arm)].iloc[0]
    assert row.outcome == ("timeout" if outcome == "no_usage" else outcome)
    stats = aggregate(frame)
    baseline = frame[(frame.task == "next") & (frame.method == arm)].iloc[0]
    assert stats[arm]["accuracy"][0] == baseline.accuracy / 2
    if outcome == "no_answer":
        assert row.accuracy == 0 and row.tokens == 4.1
    elif outcome == "no_usage":
        assert ("hard", "serial") not in calls
        assert (
            frame[(frame.task == "hard") & (frame.method == "serial")].iloc[0].outcome
            == "unmatched"
        )
        render(frame, frame, tmp_path / "comparison.png", "Timeout")
    elif mode == "team":
        assert (
            json.loads((root / "hard/serial/budget.json").read_text())["team_output_tokens"] == 4100
        )
        render(frame, None, tmp_path / "timeout.png", "Timeout")
    elif mode == "serial":
        assert (
            json.loads((root / "hard/serial/budget.json").read_text())["serial_output_tokens"]
            == 4100
        )


def test_generation_keeps_healthy_teammates(team, tmp_path, monkeypatch):
    def launch(cell, output, timeout):
        write_export(output, cell, 4100, "timeout")

    monkeypatch.setattr(jobs, "launch", launch)
    sync = Mock()
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=sync))
    monkeypatch.setattr(jobs, "checked_arms", Mock(side_effect=AssertionError))
    output = tmp_path / "generation"
    jobs.run_cell(team, output, "destination", evaluation=False)
    assert (output / "cell.json").is_file()
    assert len(jobs.trials(team, output)) == 4
    sync.assert_called_once()
