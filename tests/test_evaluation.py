"""Test real Legion summaries and token matching without submitting any jobs."""

import json
import time
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from huggingface_hub.errors import BucketNotFoundError, GatedRepoError, RepositoryNotFoundError
from legion import evidence
from legion.harbor.spec import substitute
from legion.models import load_spec_yaml

import smol_swarm
from scripts import run_eval_suite as suite
from scripts.plot_results import aggregate, load, render
from smol_swarm import ROOT, jobs


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.fixture
def team():
    path = ROOT / "evaluation/specs/smallmath.yaml"
    cell = substitute(
        load_spec_yaml(path.read_text()),
        {"BOARD_SPACE": "test"},
    )
    jobs.resolve_paths(cell, path)
    jobs.resolve_targets(cell, "alice")
    return cell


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
    elif failure == "unextractable_vote":
        records[1]["answer"] = None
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
    monkeypatch.setenv("LEGION_STATE_BUCKET", "jobs-artifacts")
    assert jobs.runtime_bucket("alice") == "alice/jobs-artifacts"
    monkeypatch.setenv("LEGION_STATE_BUCKET", "hf://buckets/alice/jobs-artifacts/")
    assert jobs.runtime_bucket("org") == "alice/jobs-artifacts"
    monkeypatch.setenv("LEGION_STATE_BUCKET", "alice/public")
    with pytest.raises(ValueError, match="credentials"):
        jobs.runtime_bucket("alice")


def test_release_on_error(monkeypatch, team, tmp_path, hub, caplog):
    client = Mock()
    client.swarms.side_effect = lambda: (
        [{"swarm": client.swarm.call_args.args[0]}]
        if client.swarm.called and not client.delete.called
        else []
    )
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
    whoami = Mock(return_value={"name": "alice"})
    monkeypatch.setattr("huggingface_hub.HfApi.whoami", whoami)
    assert smol_swarm.namespace(True) == "your-username"
    assert smol_swarm.namespace() == "alice"
    whoami.assert_called_once_with()


def test_sft_checkpoint(monkeypatch, capsys):
    import sys

    monkeypatch.setattr(suite.HfApi, "whoami", Mock(side_effect=AssertionError))
    lookup = Mock()
    monkeypatch.setattr(suite.HfApi, "model_info", lookup)
    options = ["run_eval_suite.py", "--label", "sft", "--namespace", "org"]
    monkeypatch.setattr(sys, "argv", [*options, "--dry-run"])
    suite.main()
    preview = capsys.readouterr().out
    assert "org/SmolSwarm-9B-SFT@main" in preview
    assert "hf://buckets/org/smol-swarm-evals/smallmath/sft" in preview
    lookup.assert_not_called()

    evaluate = Mock()
    monkeypatch.setattr(suite, "evaluate", evaluate)
    monkeypatch.setattr(sys, "argv", options)
    suite.main()
    lookup.assert_called_once_with("org/SmolSwarm-9B-SFT", revision="main")
    assert evaluate.call_count == 2
    for call in evaluate.call_args_list:
        args, _, owner = call.args
        assert owner == "org" and args.model == "org/SmolSwarm-9B-SFT"
        assert args.revision == "main"

    monkeypatch.setattr(sys, "argv", [*options, "--model", "bob/x", "--revision", "v1"])
    suite.main()
    assert lookup.call_count == 1
    args = evaluate.call_args.args[0]
    assert args.model == "bob/x" and args.revision == "v1"


@pytest.mark.parametrize("error", [RepositoryNotFoundError, GatedRepoError])
def test_inaccessible_sft_checkpoint(monkeypatch, capsys, error):
    import sys

    monkeypatch.setattr(sys, "argv", ["run_eval_suite.py", "--label", "sft", "--namespace", "org"])
    lookup = Mock(side_effect=error("inaccessible", response=Mock(headers={})))
    monkeypatch.setattr(suite.HfApi, "model_info", lookup)
    with pytest.raises(SystemExit) as exc:
        suite.main()
    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert "Cannot access org/SmolSwarm-9B-SFT" in message
    assert "--namespace" in message and "--model and --revision" in message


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


@pytest.mark.parametrize("owner", ["alice", "other-org"])
def test_export_uses_controller_metadata(monkeypatch, team, tmp_path, hub, owner):
    team["bucket_id"] = f"{owner}/smol-swarm-evals"
    team["resources"]["message_board"]["space_id"] = f"{owner}/preview"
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
    destination = f"hf://buckets/{owner}/smol-swarm-evals/smallmath/base"
    jobs.run_cell(team, tmp_path / "out", destination)
    hub.create_bucket.assert_called_once_with(
        f"{owner}/smol-swarm-evals", visibility="public", exist_ok=True
    )
    assert exporter.call_args.args[0][0].spec == {"mode": "team"}
    assert shell.call_args_list[0].args[0][:2] == ["legion", "launch"]
    assert shell.call_args.args[0][:3] == ["hf", "buckets", "sync"]
    assert shell.call_args.args[0][-1] == destination
    board = hub.repo_exists.call_args.args[0]
    assert board.startswith(f"{owner}/smol-")
    hub.bucket_info.assert_any_call("alice/jobs-artifacts")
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
        assert json.loads((Path(command[-2]) / "cell.json").read_text()) == team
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
        ("parallel", "unextractable_vote", "Vote@4"),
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
    expected = baseline.accuracy if outcome in ("timeout", "no_usage") else 0
    assert stats[arm]["accuracy"][0] == (baseline.accuracy + expected) / 2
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
    import shutil

    from data.grade import graded

    team["limits"]["agent_max_turns"] = 17
    restored = tmp_path / "restored"

    def launch(cell, output, timeout):
        write_export(output, cell, 4100, "timeout")

    monkeypatch.setattr(jobs, "launch", launch)
    sync = Mock(side_effect=lambda cmd, check: shutil.copytree(cmd[-2], restored))
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=sync))
    monkeypatch.setattr(jobs, "checked_arms", Mock(side_effect=AssertionError))
    output = tmp_path / "generation"
    jobs.run_cell(team, output, "destination", evaluation=False)
    assert (output / "cell.json").is_file()
    assert len(jobs.trials(team, output)) == 4
    assert {row["agent_max_turns"] for row in graded(restored)} == {17}
    sync.assert_called_once()


@pytest.mark.parametrize(
    "failure",
    [
        {"agent_outcome": "worker_lost"},
        {"exception_type": "EnvironmentStartTimeoutError", "agent_outcome": "timeout"},
        {"exception_type": "TimeoutError"},
        {"agent_outcome": "timeout"},
        {"reward": None},
        {"reward": float("nan")},
    ],
)
def test_mixed_timeout_is_incomplete(team, tmp_path, failure):
    records = cohort(team["task"]["selector"], 4100, failure="timeout")
    records[1].update(failure)
    smol_swarm.write_rows(tmp_path / "index.jsonl", records)
    (tmp_path / "summary.json").write_text(json.dumps(evidence.summarize(records, draws=10)))
    with pytest.raises(ValueError, match="Incomplete"):
        jobs.checked_arms(team, tmp_path)


@pytest.mark.parametrize("reward", [None, 1])
@pytest.mark.parametrize("mode", ["team", "parallel", "serial"])
def test_timeout_grade_and_cost(team, tmp_path, mode, reward):
    cell = suite.make_arm(team, mode)
    records = cohort(team["task"]["selector"], 4000, mode, "timeout")
    records[0].update(answer="1" if reward else "0", reward=reward)
    smol_swarm.write_rows(tmp_path / "index.jsonl", records)
    (tmp_path / "summary.json").write_text(json.dumps(evidence.summarize(records, draws=10)))
    arms = jobs.checked_arms(cell, tmp_path, annotate=True)
    assert all(arm["outcome"] == "timeout" for arm in arms.values())
    for name, arm in arms.items():
        assert arm["output_tokens"] == (1000 if name == "S1" else 4000)
    mean = 0.75 if reward else 0.5
    if mode == "parallel":
        assert arms["S1"]["accuracy"] == mean
        assert arms["Pass@4"]["accuracy"] == 1
        assert arms["Vote@4"]["accuracy"] == 1
        assert arms["Select@4"]["accuracy"] == (reward or 0)
    elif mode == "team":
        assert arms["Team@4"]["accuracy"] == mean
    else:
        assert arms["serial"]["accuracy"] == (reward or 0)


def test_stale_pending(team, tmp_path, monkeypatch):
    pending = tmp_path / ".partial-team-sync"
    pending.mkdir()
    (pending / "config.json").write_text("{}")
    monkeypatch.setattr(jobs, "launch", lambda cell, work, timeout: write_export(work, cell, 5000))
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=Mock()))
    jobs.run_cell(team, tmp_path / "team", "destination", resume=True)
    assert not pending.exists()


def test_common_coverage_and_unmatched(tmp_path):
    for i in range(3):
        for mode in ("team", "parallel", "serial"):
            root = tmp_path / f"task-{i}" / mode
            root.mkdir(parents=True)
            (root / "summary.json").write_text(json.dumps(summary(str(i), (i + 1) * 1000, mode)))
    base = load(tmp_path)
    sft = base.copy()
    serial = base.method == "serial"
    base.loc[serial, "accuracy"] = 100
    base.loc[serial & (base.task == "2"), ["accuracy", "tokens", "minutes", "outcome"]] = [
        None,
        None,
        None,
        "unmatched",
    ]
    sft.loc[(sft.task == "1") & (sft.method == "S1"), ["minutes", "outcome"]] = [None, "timeout"]
    base.loc[base.task == "1", "minutes"] = 100
    stats = aggregate(base, sft)
    assert stats["serial"]["accuracy"][0] == pytest.approx(200 / 3)
    assert stats["Team@4"]["tokens"][0] == 1.5
    assert stats["Team@4"]["minutes"][0] == 48 / 60
    render(base, sft, tmp_path / "compare.png", "coverage")
    csv = load(tmp_path / "compare.csv")
    assert set(csv.unmatched_count) == {1}
    assert set(csv.loc[csv.method == "serial", "tokens_measured"]) == {2}
    assert set(csv.loc[csv.method == "Team@4", "tokens_measured"]) == {3}
    assert csv.loc[csv.minutes_included, "task"].nunique() == 1
    assert set(load(tmp_path / "compare.sft.csv").unmatched_count) == {0}


@pytest.mark.parametrize("selector", [True, False])
@pytest.mark.parametrize("vote", [True, False])
def test_custom_benchmark(team, tmp_path, monkeypatch, capsys, selector, vote):
    import sys

    import yaml

    from scripts import plot_results

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("huggingface_hub.HfApi.whoami", Mock(return_value={"name": "alice"}))
    team["agents"]["count"] = team["workers"]["agents_per_worker"] = 2
    team["loop"]["while"]["agent_output_tokens"] = 6000
    if not selector:
        team.pop("selector")
        team["agents"] = {"roles": {"builder": {"count": 1}, "checker": {"count": 1}}}
        team.pop("resources")
        team.pop("tools")
    (tmp_path / "custom.yaml").write_text(yaml.safe_dump(team))
    manifest = tmp_path / "manifest.yaml"
    bench = {
        "spec": "custom.yaml",
        "repo": "bob/projects",
        "revision": "tasks-branch",
        "tasks": ["build"],
        "title": "Software",
        "vote": vote,
        "solo_prompt": "Build the project.",
    }
    manifest.write_text(
        yaml.safe_dump(
            {"model": "bob/new", "revision": "model-branch", "benchmarks": {"software": bench}}
        )
    )
    options = ["--benchmarks", str(manifest), "--benchmark", "software"]
    monkeypatch.setattr(sys, "argv", ["run_eval_suite.py", *options, "--dry-run"])
    suite.main()
    out = capsys.readouterr().out
    assert (
        "bob/new@model-branch" in out
        and "team@2" in out
        and "parallel@2" in out
        and "Team@2" in out
    )

    def launch(cell, output, timeout):
        mode = cell["mode"]
        assert cell["task"] == {
            "repo": "bob/projects",
            "revision": "tasks-branch",
            "selector": "build",
        }
        if mode == "parallel":
            assert cell["loop"]["prompt"] == "Build the project."
            assert cell["loop"]["while"]["agent_output_tokens"] == 6000
        if mode == "serial":
            assert cell["loop"]["while"]["agent_output_tokens"] == 1952
        k = jobs.agent_count(cell)
        records = cohort("build", 4000, mode)[:k]
        for row in records:
            row.update(planned_agents=k, selector_configured=selector and mode != "serial")
            if not vote:
                row["answer"] = None
        smol_swarm.write_rows(output / "index.jsonl", records)
        (output / "summary.json").write_text(json.dumps(evidence.summarize(records, draws=10)))

    monkeypatch.setattr(jobs, "launch", launch)
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=Mock()))
    monkeypatch.setattr(sys, "argv", ["run_eval_suite.py", *options])
    suite.main()
    monkeypatch.setattr(sys, "argv", ["plot_results.py", *options, "--output", "plot.png"])
    plot_results.main()
    stats = aggregate(load(tmp_path / "plot.csv"))
    assert ("Select@2" in stats) == selector
    assert ("Vote@2" in stats) == vote
    assert ("Vote@2" in set(load(tmp_path / "exports/software/base").method)) == vote
    monkeypatch.setattr(jobs, "launch", Mock(side_effect=AssertionError))
    monkeypatch.setattr(sys, "argv", ["run_eval_suite.py", *options, "--resume"])
    suite.main()
    assert stats["Team@2"]["accuracy"][0] == 50
    assert stats["Pass@2"]["accuracy"][0] == 100
    assert stats["S1"]["tokens"][0] == 2
    assert (tmp_path / "plot.png").is_file()


def test_plot_raw_timeout(team, tmp_path):
    write_export(tmp_path, suite.make_arm(team, "parallel"), 8000, "timeout")
    data = load(tmp_path).set_index("method")
    assert data.loc["Pass@4", "accuracy"] == 100
    assert data.loc["S1", "accuracy"] == 50
    assert data.loc["S1", "tokens"] == 2
    assert data.loc["Vote@4", "outcome"] == "timeout"


def test_bare_timeout_is_not_an_agent_deadline(team, tmp_path):
    records = cohort(team["task"]["selector"], 4100, "team", "timeout")
    records[0]["exception_type"] = "TimeoutError"
    smol_swarm.write_rows(tmp_path / "index.jsonl", records)
    (tmp_path / "summary.json").write_text(json.dumps(evidence.summarize(records, draws=10)))
    with pytest.raises(ValueError, match="Incomplete"):
        jobs.checked_arms(team, tmp_path)


@pytest.mark.parametrize("unextractable", [True, False])
def test_timeout_abstains_and_checks_correct_votes(team, tmp_path, unextractable):
    records = cohort(team["task"]["selector"], 4000, "parallel", "timeout")
    for row, answer, reward in zip(records, ["5", "5", "5", "6"], [None, 1, 1, 0], strict=True):
        row.update(answer=answer, reward=reward)
    if unextractable:
        records[1]["answer"] = None
    smol_swarm.write_rows(tmp_path / "index.jsonl", records)
    (tmp_path / "summary.json").write_text(json.dumps(evidence.summarize(records, draws=10)))
    votes, timeout = jobs.trial_votes(records)
    assert timeout and votes[0] == (None, False)
    cell = suite.make_arm(team, "parallel")
    arms = jobs.checked_arms(cell, tmp_path)
    assert arms["Vote@4"]["accuracy"] == (None if unextractable else 1)
    assert arms["Pass@4"]["accuracy"] == 1
    assert arms["S1"]["accuracy"] == 0.5
    assert "Vote@4" not in jobs.checked_arms(cell, tmp_path, annotate=True, vote_enabled=False)
    assert "Vote@4" not in set(load(tmp_path).method)


@pytest.mark.parametrize("metric", ["minutes", "tokens"])
def test_no_common_measurements(tmp_path, metric):
    for mode in ("team", "parallel", "serial"):
        folder = tmp_path / mode
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps(summary("one", 1000, mode)))
    data = load(tmp_path)
    data.loc[data.method == "serial", [metric, "outcome"]] = [None, "timeout"]
    with pytest.raises(ValueError, match=f"No common tasks with {metric}"):
        render(data, None, tmp_path / "plot.png", "Missing measurements")


@pytest.mark.parametrize(
    "setting", ["model: alice/model", "revision: a123", "model: alice/model\nrevision: null"]
)
def test_manifest_model_revision_pair(tmp_path, setting):
    path = tmp_path / "benchmarks.yaml"
    path.write_text(setting + "\nbenchmarks: {}\n")
    with pytest.raises(ValueError, match="both model and revision"):
        suite.manifest(path)


def test_concurrent_controllers(monkeypatch, team, tmp_path, hub):
    client = Mock()
    client.swarms.return_value = []
    monkeypatch.setattr(jobs, "Client", lambda: client)
    monkeypatch.setenv("LEGION_URL", "https://one--7860.hf.jobs")

    def run(*args):
        with pytest.raises(jobs.ControllerBusy, match="network group"):
            jobs.launch(team, tmp_path, 1)
        with monkeypatch.context() as nested:
            nested.setenv("LEGION_URL", "https://two--7860.hf.jobs")
            other = Mock()
            nested.setattr(jobs, "launch_isolated", other)
            jobs.launch(team, tmp_path, 1)
            other.assert_called_once()

    monkeypatch.setattr(jobs, "launch_isolated", run)
    jobs.launch(team, tmp_path, 1)
    # A different host can already own this controller after the local lock is released.
    client.swarms.return_value = [{"swarm": "elsewhere"}, {"swarm": "another"}]
    with pytest.raises(
        jobs.ControllerBusy, match="elsewhere, another.*legion stop NAME --delete.*LEGION_URL"
    ):
        jobs.launch(team, tmp_path, 1)
    assert client.swarms.call_count == 4
    hub.create_bucket.assert_not_called()
    client.delete.assert_not_called()


@pytest.mark.parametrize("field", ["url", "model", "inference"])
def test_eval_rejects_shared_state_and_mixed_checkpoints(team, field, monkeypatch):
    if field == "url":
        team["resources"]["message_board"] = {
            "url": "https://board.example.org",
            "token_env": "TOKEN",
        }
        message = "fresh board"
    else:
        override = "other/model" if field == "model" else {"revision": "old"}
        team["agents"] = {"roles": {"builder": {"count": 2, field: override}}}
        message = "agents.roles.builder"
    monkeypatch.setattr(suite, "load_spec_yaml", lambda _: team)
    with pytest.raises(ValueError, match=message):
        suite.evaluate(
            Namespace(model="alice/sft", revision="new", dry_run=True), "smallmath", "alice"
        )


@pytest.mark.parametrize("vote", [True, False])
def test_resume_keeps_vote_setting(team, tmp_path, monkeypatch, vote):
    cell = suite.make_arm(team, "parallel")
    output = tmp_path / "parallel"

    def launch(spec, path, timeout):
        assert "vote" not in spec
        write_export(path, spec, 4100, "no_answer")

    def sync(command, check):
        path = Path(command[-2])
        assert json.loads((path / "cell.json").read_text())["vote"] is vote
        assert json.loads((path / "summary.json").read_text())["vote_enabled"] is vote

    shell = Mock(side_effect=sync)
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=shell))
    monkeypatch.setattr(jobs, "launch", launch)
    jobs.run_cell(cell, output, "destination", vote_enabled=vote)
    before = (output / "summary.json").read_bytes()
    with pytest.raises(ValueError, match="Configuration changed"):
        jobs.run_cell(cell, output, "destination", vote_enabled=not vote, resume=True)
    (output / "cell.json").write_text(json.dumps(cell))
    jobs.run_cell(cell, output, "destination", vote_enabled=vote, resume=True)
    with pytest.raises(ValueError, match="Configuration changed"):
        jobs.run_cell(cell, output, "destination", vote_enabled=not vote, resume=True)
    assert before == (output / "summary.json").read_bytes()
    shell.assert_called_once()


def test_back_to_back_cells_wait_for_deletion(team, tmp_path, monkeypatch, hub):
    client = Mock()
    monkeypatch.setenv("LEGION_URL", "https://test--7860.hf.jobs")
    monkeypatch.setattr(jobs, "Client", lambda: client)
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=Mock()))
    monkeypatch.setattr(jobs, "remove_board", Mock())
    monkeypatch.setattr(jobs.export, "Bucket", Mock())
    monkeypatch.setattr(jobs.export, "export", Mock())
    monkeypatch.setattr(jobs, "wait_for_trials", lambda *_: {"mode": "team"})
    monkeypatch.setattr(
        jobs,
        "uuid4",
        Mock(side_effect=[SimpleNamespace(hex="a" * 16), SimpleNamespace(hex="b" * 16)]),
    )
    first = [{"swarm": "smol-" + "a" * 16}]
    second = [{"swarm": "smol-" + "b" * 16}]
    client.swarms.side_effect = [[], first, first, first, first, [], [], second, []]
    sleep = Mock()
    monkeypatch.setattr(jobs.time, "sleep", sleep)
    jobs.launch(team, tmp_path / "one", 60)
    assert sleep.call_count == 3
    jobs.launch(team, tmp_path / "two", 60)
    assert [c.args[0] for c in client.delete.call_args_list] == [
        first[0]["swarm"],
        second[0]["swarm"],
    ]


@pytest.mark.parametrize("offline", [True, False])
def test_stalled_deletion_is_bounded(monkeypatch, caplog, offline):
    client = Mock()
    if offline:
        client.swarms.side_effect = jobs.ClientError("proxy unavailable", status=503)
    else:
        client.swarms.return_value = [{"swarm": "stuck"}]
    clock = SimpleNamespace(monotonic=Mock(side_effect=[0, 599, 600]), sleep=Mock())
    monkeypatch.setattr(jobs, "time", clock)
    jobs.delete_swarm(client, "stuck")
    client.delete.assert_called_once_with("stuck")
    clock.sleep.assert_called_once_with(1)
    assert "legion status stuck" in caplog.text


@pytest.mark.parametrize("failure", ["poll", "delete", "list"])
def test_controller_cleanup_error_preserves_export(
    team, tmp_path, monkeypatch, hub, caplog, failure
):
    client = Mock()
    name = "smol-" + "a" * 16
    registered = [{"swarm": name}]
    error = jobs.ClientError("proxy unavailable", status=503)
    if failure == "poll":
        client.swarms.side_effect = [[], registered, registered, error, []]
    elif failure == "delete":
        client.swarms.side_effect = [[], registered]
        client.delete.side_effect = error
    else:
        client.swarms.side_effect = [[], error]
    monkeypatch.setenv("LEGION_URL", "https://test--7860.hf.jobs")
    monkeypatch.setattr(jobs, "uuid4", lambda: SimpleNamespace(hex="a" * 16))
    monkeypatch.setattr(jobs, "Client", lambda: client)
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(run=Mock()))
    monkeypatch.setattr(jobs, "remove_board", Mock())
    monkeypatch.setattr(jobs, "wait_for_trials", lambda *_: {"mode": "team"})
    monkeypatch.setattr(jobs.export, "Bucket", Mock())
    monkeypatch.setattr(
        jobs.export, "export", lambda sources, path, secrets: write_export(path, team, 3000)
    )
    sleep = Mock()
    monkeypatch.setattr(jobs.time, "sleep", sleep)
    output = tmp_path / "out"
    jobs.run_cell(team, output, "hf://buckets/alice/test")
    assert (output / "index.jsonl").is_file()
    assert (output / "cell.json").is_file()
    assert "503" in caplog.text and name in caplog.text
    if failure == "poll":
        client.delete.assert_called_once_with(name)
        assert client.swarms.call_count == 5
        assert sleep.call_count == 2


@pytest.mark.parametrize(
    "target,expected",
    [
        ("results", "my-org/results/example"),
        ("other-org/results", "other-org/results/example"),
        ("hf://buckets/other-org/results", "other-org/results/example"),
        ("hf://buckets/other-org/results/custom/path/", "other-org/results/custom/path"),
        (None, "spec-owner/results/example"),
    ],
)
def test_preview_targets(tmp_path, capsys, monkeypatch, target, expected):
    import sys

    import yaml

    monkeypatch.setattr(suite.HfApi, "whoami", Mock(side_effect=AssertionError))
    spec = load_spec_yaml((ROOT / "evaluation/specs/smallmath.yaml").read_text())
    spec["bucket_id"] = "spec-owner/results"
    spec["team_file"] = str(ROOT / "evaluation/specs/team.md")
    (tmp_path / "team.yaml").write_text(yaml.safe_dump(spec))
    bench = {"spec": "team.yaml", "repo": "problems", "revision": "v1", "tasks": ["build"]}
    if target:
        bench["export"] = target
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump({"benchmarks": {"example": bench}}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_eval_suite.py",
            "--dry-run",
            "--namespace",
            "my-org",
            "--benchmarks",
            str(path),
            "--model",
            "checkpoint",
            "--revision",
            "v2",
        ],
    )
    suite.main()
    out = capsys.readouterr().out
    assert f"my-org/checkpoint@v2 | hf://buckets/{expected}/base" in out
    assert "my-org/problems@v1" in out
