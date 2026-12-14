"""Test real Legion summaries and token matching without submitting any jobs."""

import json
import time
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from legion import evidence
from legion.harbor.spec import substitute
from legion.models import load_spec_yaml

import smol_swarm
from scripts import run_eval_suite as suite
from scripts.plot_results import METHODS, aggregate, load, render
from smol_swarm import ROOT, jobs


@pytest.fixture
def team():
    return substitute(
        load_spec_yaml((ROOT / "evaluation/specs/smallmath.yaml").read_text()),
        {"BOARD_SPACE": "test", "HF_NAMESPACE": "alice"},
    )


def summary(task, tokens):
    records = [
        {
            "task": task,
            "mode": "team",
            "planned_agents": 4,
            "agent": str(agent),
            "trial": "t1",
            "job": "test",
            "reward": agent % 2,
            "tokens": {"output": tokens, "total_input": 1000},
        }
        for agent in range(4)
    ]
    return evidence.summarize(records, draws=10)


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


def test_stage_order_and_resume(tmp_path, monkeypatch):
    calls = []

    def fake_run(cell, output, destination):
        name = cell["task"]["selector"]
        assert destination.startswith("hf://buckets/alice/smol-swarm-evals/smallmath/base/")
        calls.append((cell["mode"], cell["loop"]["while"]["agent_output_tokens"]))
        output.mkdir(parents=True)
        (output / "summary.json").write_text(json.dumps(summary(name, 3000 + int(name[-1]))))

    monkeypatch.setattr(suite, "selectors", lambda bench: ["smallmath-0001", "smallmath-0002"])
    monkeypatch.setattr(suite, "run_cell", fake_run)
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


def test_release_on_error(monkeypatch, team, tmp_path):
    client = Mock()
    client.swarms.side_effect = lambda: [{"swarm": client.swarm.call_args.args[0]}]
    client.swarm.side_effect = RuntimeError("controller failure")
    monkeypatch.setenv("LEGION_URL", "https://test--7860.hf.jobs")
    monkeypatch.setattr(jobs, "Client", lambda: client)
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=Mock()))
    with pytest.raises(RuntimeError, match="controller failure"):
        jobs.run_cell(team, tmp_path / "out", "hf://buckets/alice/test")
    client.delete.assert_called_once_with(client.swarm.call_args.args[0])


def test_namespace(monkeypatch):
    monkeypatch.delenv("HF_NAMESPACE", raising=False)
    monkeypatch.setattr("huggingface_hub.whoami", lambda: {"name": "alice"})
    assert smol_swarm.namespace(True) == "your-username"
    assert smol_swarm.namespace() == "alice"
    monkeypatch.setenv("HF_NAMESPACE", "me")
    assert smol_swarm.namespace() == "me"


def test_both_figures(tmp_path):
    data = {
        "rates": {"decode_rate": 100},
        "per_task": [
            {
                "task": f"problem-{i}",
                "arms": {
                    name: {
                        "accuracy": (i + j) % 5 / 4,
                        "latency_s": 60 * (1 + j),
                        "output_tokens": 1000 * (1 + j),
                    }
                    for j, name in enumerate(METHODS)
                },
            }
            for i in range(5)
        ],
    }
    (tmp_path / "summary.json").write_text(json.dumps(data))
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


def test_export_uses_controller_metadata(monkeypatch, team, tmp_path):
    client = Mock()
    client.swarms.return_value = []
    monkeypatch.setenv("LEGION_URL", "https://test--7860.hf.jobs")
    monkeypatch.setattr(jobs, "Client", lambda: client)
    monkeypatch.setattr(jobs, "wait_for_trials", lambda *_: {"mode": "team"})
    shell = Mock()
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=shell))
    bucket = Mock()
    monkeypatch.setattr(jobs.export, "Bucket", lambda *_: bucket)
    exporter = Mock(return_value=[{"agent": i, "trial": "t1"} for i in range(4)])
    monkeypatch.setattr(jobs.export, "export", exporter)
    destination = "hf://buckets/alice/test"
    jobs.run_cell(team, tmp_path / "out", destination)
    assert exporter.call_args.args[0][0].spec == {"mode": "team"}
    assert shell.call_args_list[0].args[0][:2] == ["legion", "launch"]
    assert shell.call_args.args[0] == ["hf", "buckets", "sync", str(tmp_path / "out"), destination]
