"""Exercise task preparation, grading, filtering and message serialization offline."""

import json
import sys
import tomllib
from types import SimpleNamespace
from unittest.mock import Mock

import httpx2
import pytest
from harbor.models.task.config import TaskConfig
from jinja2 import TemplateError
from tokenizers.pre_tokenizers import ByteLevel
from transformers import Qwen3_5Tokenizer
from trl.chat_template_utils import get_training_chat_template, qwen3_5_think_chat_template

from data import to_messages
from data.filter import clean_collab
from data.filter.clean_collab import MAX_LENGTH, rejection
from data.generate import run
from data.generate.run import write_task
from data.grade import equivalent, graded, write_grades
from data.to_messages import convert, training_dataset
from smol_swarm import BENCHMARKS, write_rows
from smol_swarm.messages import messages, training_example

PROBLEM = {"task": "train-001", "problem": "Compute 2+2", "reference": "4"}


@pytest.fixture
def trace():
    return {
        "agent_correct": True,
        "team_correct": False,
        "failed": False,
        "problem": "Compute 2+2",
        "answer": "4",
        "steps": [
            {"source": "user", "message": "Compute 2+2"},
            {
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {
                        "tool_call_id": "a",
                        "function_name": "bash",
                        "arguments": {"command": "legion-tool message_board.read"},
                    },
                    {
                        "tool_call_id": "b",
                        "function_name": "write",
                        "arguments": {"path": "/app/answer.txt", "content": "4"},
                    },
                ],
                "observation": {
                    "results": [
                        {"source_call_id": "b", "content": "ok"},
                        {
                            "source_call_id": "a",
                            "content": [{"type": "text", "text": "I got four"}],
                        },
                    ]
                },
            },
            {"source": "agent", "message": "Done"},
        ],
    }


def encode(chat, tools):
    assert tools
    return {"input_ids": [0] * MAX_LENGTH, "assistant_masks": [0, 1]}


def test_task(tmp_path):
    write_task(tmp_path, PROBLEM)
    task = tmp_path / "tasks/train-001"
    cfg = TaskConfig.model_validate(tomllib.loads((task / "task.toml").read_text()))
    assert cfg.environment.docker_image == BENCHMARKS["image"]
    assert cfg.verifier.environment_mode == "separate"
    assert (task / "tests/reference.txt").read_text() == "4"
    assert "4" not in (task / "instruction.md").read_text()
    with pytest.raises(ValueError):
        write_task(tmp_path, {**PROBLEM, "task": "../other"})


def test_grade(tmp_path, trace):
    first = {
        "job": "j",
        "run_outcome": "timeout",
        "agent": "agent-001",
        "answer": "4",
        "selection": {"agent": "agent-002"},
        "trial": "t10",
        "task": "smol-swarm/train-001",
    }
    write_rows(
        tmp_path / "index.jsonl",
        [
            first,
            {**first, "trial": "t9", "answer": "5"},
            {**first, "agent": "agent-002", "answer": "5", "trial": "t11"},
        ],
    )
    folder = tmp_path / "j/t10/agent"
    folder.mkdir(parents=True)
    (folder / "trajectory.json").write_text(json.dumps({"steps": trace["steps"]}))
    write_rows(
        folder / "pi/sessions/one.jsonl",
        [
            {"type": "session", "id": "abc"},
            {
                "type": "message",
                "message": {"role": "system", "content": "Solve.", "sections": {"cwd": "/app"}},
            },
        ],
    )
    a, b = list(graded(tmp_path, {"train-001": PROBLEM}))
    assert not a["failed"] and a["system_prompt"] == "Solve.\n\n/app"
    assert a["steps"] == trace["steps"] and a["agent_correct"] and not a["team_correct"]
    assert not b["agent_correct"] and not b["team_correct"]
    judge = Mock()
    judge.chat_completion.return_value.choices = [
        SimpleNamespace(message=SimpleNamespace(content=None))
    ]
    a, b = list(graded(tmp_path, {"train-001": PROBLEM}, judge))
    assert not a["judge_failed"] and b["judge_failed"] and not b["agent_correct"]


def test_judge():
    judge = Mock()
    assert equivalent("?", " 0 ", 0, judge)
    assert not equivalent("?", None, 0, judge)
    assert equivalent("?", r"$\boxed{\frac{3}{8}}$.", "0.375", judge)
    assert equivalent("?", "24.0", "$24$", judge)
    assert equivalent("?", r"\sqrt{8}", "2*sqrt(2)", judge)
    assert not equivalent("?", "1/0", "0")
    assert not equivalent("?", "2**(10**50)", "4")
    judge.chat_completion.assert_not_called()
    reply = SimpleNamespace(content=" **yes!** ")
    judge.chat_completion.return_value.choices = [SimpleNamespace(message=reply)]
    assert equivalent("?", "half", "1/2", judge)
    assert judge.chat_completion.call_args.kwargs["max_tokens"] >= 1024
    reply.content = "No."
    assert equivalent("?", "half", "1", judge) is False
    for reply.content in (None, "unclear"):
        assert equivalent("?", "half", "1", judge) is None


def test_retry_and_atomic_grades(tmp_path, monkeypatch):
    sleep = Mock()
    monkeypatch.setattr("data.grade.time.sleep", sleep)
    judge = Mock()
    judge.chat_completion.side_effect = [
        httpx2.ConnectError("network"),
        TimeoutError(),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="YES"))]),
    ]
    assert equivalent("?", "half", "0.5", judge)
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2]
    judge.chat_completion.side_effect = TimeoutError()
    assert equivalent("?", "half", "0.5", judge) is None
    output = tmp_path / "graded.jsonl"
    output.write_text("prior")

    def interrupted():
        yield {"grade": 1}
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        write_grades(output, interrupted())
    assert output.read_text() == "prior"
    write_grades(output, [{"grade": 1}])
    assert json.loads(output.read_text()) == {"grade": 1}


@pytest.mark.parametrize(
    "reason",
    [
        "failed_trial",
        "missing_problem_or_answer",
        "malformed_messages_or_tools",
        "missing_dialogue",
        "unfinished_turn",
        "redacted_content",
        "repetition",
        "incorrect_agent",
        "no_board_activity",
    ],
)
def test_exclusions(trace, reason):
    steps = trace["steps"]
    match reason:
        case "failed_trial":
            trace["failed"] = True
        case "missing_problem_or_answer":
            trace["answer"] = " "
        case "malformed_messages_or_tools":
            steps[1]["observation"]["results"].pop()
        case "missing_dialogue":
            steps.pop(0)
        case "unfinished_turn":
            steps.append(steps[0])
        case "redacted_content":
            steps[0]["message"] = "[redacted]"
        case "repetition":
            steps.extend([steps[-1]] * 2)
        case "incorrect_agent":
            trace["agent_correct"] = False
        case "no_board_activity":
            steps.pop(1)
    assert rejection(trace, encode) == reason


def test_relaxed_and_cap(trace):
    assert rejection(trace, encode) is None
    assert rejection(trace, encode, MAX_LENGTH - 1) == "too_long"
    assert (
        rejection(trace, lambda _, tools: {"input_ids": [1], "assistant_masks": [0]})
        == "no_supervised_tokens"
    )


def test_conversation_roundtrip(tmp_path, trace):
    write_rows(tmp_path / "kept.jsonl", [trace])
    write_rows(tmp_path / "chat.jsonl", convert(tmp_path / "kept.jsonl"))
    dataset = training_dataset(tmp_path / "chat.jsonl")
    chat = dataset[0]["messages"]
    assert chat[0]["role"] == "system" and "coding assistant" in chat[0]["content"]
    chat = chat[1:]
    assert chat == messages(trace["steps"])
    assert [m["role"] for m in chat] == ["user", "assistant", "tool", "tool", "assistant"]
    assert chat[2]["tool_call_id"] == "a" and chat[2]["content"] == "I got four"
    assert chat[3]["tool_call_id"] == "b" and chat[3]["content"] == "ok"
    assert set(dataset.column_names) == {"messages", "tools"}
    assert dataset[0] == training_example(trace)


@pytest.mark.parametrize("options,owner", [([], "alice"), (["--namespace", "org"], "org")])
def test_generation_defaults(monkeypatch, tmp_path, options, owner):
    monkeypatch.setattr("huggingface_hub.HfApi.whoami", Mock(return_value={"name": "alice"}))
    api = Mock()
    api.upload_folder.return_value.oid = "upload-id"
    monkeypatch.setattr(run, "HfApi", lambda: api)
    monkeypatch.setattr(run, "run_cell", Mock())
    problems = tmp_path / "problems.jsonl"
    write_rows(problems, [PROBLEM])
    monkeypatch.setattr(
        sys, "argv", ["run.py", "--problems", str(problems), "--output", str(tmp_path), *options]
    )
    run.main()
    api.create_repo.assert_called_once_with(
        f"{owner}/smol-swarm-tasks", repo_type="dataset", private=False, exist_ok=True
    )
    cell = run.run_cell.call_args.args[0]
    assert cell["namespace"] == owner
    assert cell["task"]["repo"] == f"{owner}/smol-swarm-tasks"
    assert cell["task"]["revision"] == "main"
    assert run.run_cell.call_args.args[2].endswith(f"/exports/upload-id/{PROBLEM['task']}")
    assert cell["bucket_id"] == f"{owner}/smol-swarm-traces"
    assert cell["resources"]["message_board"]["space_id"] == f"{owner}/smol-preview"


@pytest.mark.parametrize(
    "options,owner", [([], "alice"), (["--dataset", "org/smol-swarm-sft"], "org")]
)
def test_dataset_defaults(monkeypatch, tmp_path, trace, options, owner):
    whoami = Mock(return_value={"name": "alice"})
    monkeypatch.setattr("huggingface_hub.HfApi.whoami", whoami)
    source = tmp_path / "input.jsonl"
    write_rows(source, [trace])
    dataset = Mock()
    monkeypatch.setattr(to_messages, "training_dataset", lambda path: dataset)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "to_messages.py",
            str(source),
            "--output",
            str(tmp_path / "messages.jsonl"),
            "--push",
            *options,
        ],
    )
    to_messages.main()
    assert whoami.call_count == (0 if options else 1)
    dataset.push_to_hub.assert_called_once_with(
        f"{owner}/smol-swarm-sft", config_name="default", split="train", private=False
    )


def test_training_template_and_mask(trace, monkeypatch):
    trace["system_prompt"] = "Work together."
    trace["steps"][1:1] = [
        {"source": "system", "message": "Notice", "extra": {"pi_event_type": "custom_message"}},
        *[
            {"source": "agent", "message": "Omit", "extra": {"pi_event_type": kind}}
            for kind in ("compaction", "branch_summary")
        ],
    ]
    example = training_example(trace)
    chat, tools = example["messages"], example["tools"]
    assert [m["role"] for m in chat][:3] == ["system", "user", "user"]
    assert {t["function"]["name"] for t in tools} == {
        "bash",
        "read",
        "edit",
        "write",
    }
    tokenizer = Qwen3_5Tokenizer(
        vocab={token: i for i, token in enumerate(ByteLevel.alphabet())},
        chat_template=qwen3_5_think_chat_template,
    )
    template = get_training_chat_template(tokenizer, require_prefix_preservation=True)
    rendered = tokenizer.apply_chat_template(
        chat, tools=tools, chat_template=template, tokenize=False
    )
    assert (
        "<tools>" in rendered
        and '"parameters"' in rendered
        and "message_board.post" not in rendered
    )
    assert "Work together." in rendered and "Omit" not in rendered and "Notice" in rendered
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: tokenizer)
    encoder = clean_collab.encoder()
    assert tokenizer.chat_template == template
    encoded = encoder(chat, tools=tools)
    assert any(encoded["assistant_masks"])
    assert rejection(trace, encoder, len(encoded["input_ids"]) - 1) == "too_long"
    assert rejection(trace, Mock(side_effect=TemplateError("bad chat"))) == "template_error"
    trace["steps"].insert(0, {"source": "system", "message": "Recorded"})
    assert training_example(trace)["messages"][0]["content"].startswith(
        "Recorded\n\nYou have a hard budget"
    )


@pytest.mark.parametrize("dataset", ["a/b/c", "org/", "/x"])
def test_invalid_dataset_before_write(tmp_path, monkeypatch, dataset, capsys):
    output = tmp_path / "chat"
    monkeypatch.setattr(
        sys,
        "argv",
        ["to_messages.py", "input", "--push", "--dataset", dataset, "--output", str(output)],
    )
    with pytest.raises(SystemExit, match="2"):
        to_messages.main()
    assert "--dataset" in capsys.readouterr().err
    assert not output.exists()


def test_empty_dataset(tmp_path, monkeypatch):
    source = tmp_path / "empty"
    source.touch()
    publish = Mock()
    monkeypatch.setattr(to_messages, "training_dataset", publish)
    args = ["to_messages.py", str(source), "--output", str(tmp_path / "chat")]
    monkeypatch.setattr(sys, "argv", [*args, "--push", "--dataset", "org/data"])
    with pytest.raises(SystemExit, match="No training conversations"):
        to_messages.main()
    publish.assert_not_called()


def test_generation_continues(tmp_path, monkeypatch):
    monkeypatch.setattr("huggingface_hub.HfApi.whoami", Mock(return_value={"name": "alice"}))
    api = Mock()
    monkeypatch.setattr(run, "HfApi", lambda: api)
    launch = Mock(side_effect=[KeyError("failed"), None])
    monkeypatch.setattr(run, "run_cell", launch)
    problems = tmp_path / "problems"
    write_rows(problems, [{**PROBLEM, "task": name} for name in ("done", "old", "bad", "good")])
    write_rows(tmp_path / "done/cell.json", [{}])
    write_rows(tmp_path / "old/index.jsonl", [{}])
    monkeypatch.setattr(
        sys, "argv", ["run.py", "--problems", str(problems), "--output", str(tmp_path)]
    )
    with pytest.raises(SystemExit, match="bad"):
        run.main()
    assert [call.args[1].name for call in launch.call_args_list] == ["bad", "good"]
    assert launch.call_args.kwargs["evaluation"] is False


def test_pi_defaults_and_recorded_context(trace):
    budget = (
        "You have a hard budget of 60 model turns. "
        "Complete the task and provide your final answer within that budget."
    )
    fallback = training_example(trace)["messages"][0]["content"]
    assert fallback.endswith("\n\n" + budget)
    for line in (
        "- read: Read file contents",
        "- bash: Execute bash commands",
        "- edit: Make precise file edits",
        "- write: Create or overwrite files",
        "Use read to examine files",
        "Use edit for targeted changes.",
        "Each edits[].oldText must exactly and uniquely match",
        "Use write only for new files or complete rewrites.",
    ):
        assert line in fallback
    trace["system_prompt"] = "Session instructions"
    trace["tools"] = [
        {"name": "bash", "description": "Recorded bash", "parameters": {}},
        {"name": "write", "parameters": {}},
    ]
    example = training_example(trace)
    assert example["messages"][0]["content"] == "Session instructions\n\n" + budget
    assert [t["function"]["name"] for t in example["tools"]] == ["bash", "write"]
    assert example["tools"][0]["function"]["description"] == "Recorded bash"
    trace["system_prompt"] = fallback
    assert training_example(trace)["messages"][0]["content"] == fallback


def test_filter_configuration_error(monkeypatch, tmp_path, trace):
    monkeypatch.setattr(clean_collab, "defaults", Mock(side_effect=ValueError("wrong Pi")))
    source = tmp_path / "source"
    output = tmp_path / "clean"
    write_rows(source, [trace])
    monkeypatch.setattr(sys, "argv", ["clean_collab.py", str(source), "--output", str(output)])
    with pytest.raises(ValueError, match="wrong Pi"):
        clean_collab.main()
    assert not output.exists()


@pytest.mark.parametrize("status", [401, 402, 403, 404])
def test_judge_configuration_error(status, tmp_path):
    from huggingface_hub.errors import HfHubHTTPError

    output = tmp_path / "grades"
    output.write_text("prior")
    judge = Mock()
    judge.chat_completion.side_effect = HfHubHTTPError(
        "failed", response=Mock(headers={}, status_code=status)
    )
    with pytest.raises(HfHubHTTPError):
        write_grades(output, ({"score": equivalent("?", "x", "y", judge)} for _ in range(2)))
    assert output.read_text() == "prior"
    judge.chat_completion.assert_called_once()


def test_number_formatting():
    assert equivalent("?", "1,000", "1000")
    assert equivalent("?", "$-1,000,000.5$", "-1000000.5")
    assert equivalent("?", "(1, 2)", "(1,2)")
    assert not equivalent("?", "(1, 000)", "(1000)")
    for prediction, reference in [
        ("1, 234", "1234"),
        ("3, 125", "3125"),
        ("2 3", "23"),
        ("2   3", "23"),
    ]:
        assert not equivalent("?", prediction, reference)


@pytest.mark.parametrize("status", [400, 413])
def test_judge_row_error(status, tmp_path):
    from huggingface_hub.errors import HfHubHTTPError

    judge = Mock()
    judge.chat_completion.side_effect = HfHubHTTPError(
        "failed", response=Mock(headers={}, status_code=status)
    )
    write_rows(
        tmp_path / "index.jsonl",
        [
            {"task": "x", "job": "j", "trial": "t1", "agent": str(i), "answer": answer}
            for i, answer in enumerate(["x" * 100000, "wrong", "right"])
        ],
    )
    rows = list(graded(tmp_path, {"x": {"task": "x", "problem": "?", "reference": "right"}}, judge))
    assert [row["judge_failed"] for row in rows] == [True, True, False]
    assert rows[-1]["agent_correct"]
    judge.chat_completion.assert_called_once()


@pytest.mark.parametrize("mode", [[], ["--grader", "harbor"], ["--min-reward", "0.5"]])
def test_harbor_grading_without_answer(monkeypatch, tmp_path, trace, mode, capsys):
    from data import grade
    from smol_swarm import rows

    task = {"task": "project/build", "job": "j", "agent": "one", "trial": "t2", "reward": 1}
    write_rows(
        tmp_path / "index.jsonl",
        [
            task,
            {**task, "trial": "t1", "reward": 0},
            {**task, "agent": "two", "reward": 0.5},
            {**task, "agent": "three", "reward": None},
            {**task, "agent": "four", "reward": 0},
        ],
    )
    (tmp_path / "cell.json").write_text(json.dumps({"limits": {"agent_max_turns": 12}}))
    path = tmp_path / "j/t2/agent"
    path.mkdir(parents=True)
    trace["steps"][0]["message"] = "Build the project"
    (path / "trajectory.json").write_text(json.dumps({"steps": trace["steps"]}))
    output = tmp_path / "graded.jsonl"
    monkeypatch.setattr(sys, "argv", ["grade.py", str(tmp_path), "--output", str(output), *mode])
    grade.main()
    assert "judge_failed" not in capsys.readouterr().out
    result = list(rows(output))
    assert [r["agent_correct"] for r in result] == [True, "--min-reward" in mode, False, False]
    assert not any(r["judge_failed"] for r in result)
    good = result[0]
    assert good["answer"] is None and good["reward"] == 1
    assert rejection(good, encode) is None
    assert "12 model turns" in next(convert(output))["messages"][0]["content"]
    good["steps"].pop(1)
    assert rejection(good, encode, require_board=False) is None


@pytest.mark.parametrize(
    "mode", [["--reference"], ["--problems"], ["--grader", "answer", "--reference"]]
)
def test_reference_grading(monkeypatch, tmp_path, mode):
    from data import grade

    write_rows(
        tmp_path / "index.jsonl",
        [
            {
                "task": "train-001",
                "job": "j",
                "agent": "one",
                "trial": "t1",
                "answer": "2+2",
                "reward": 0,
            }
        ],
    )
    reference = tmp_path / "reference"
    write_rows(reference, [PROBLEM])
    output = tmp_path / "grades"
    monkeypatch.setattr(
        sys, "argv", ["grade.py", str(tmp_path), "--output", str(output), *mode, str(reference)]
    )
    grade.main()
    row = json.loads(output.read_text())
    assert row["grader"] == "answer" and row["agent_correct"]


@pytest.mark.parametrize(
    "bucket,expected",
    [
        ("custom-traces", "my-org/custom-traces"),
        ("other-org/custom-traces", "other-org/custom-traces"),
        ("hf://buckets/other-org/custom-traces", "other-org/custom-traces"),
        ("hf://buckets/other-org/custom-traces/", "other-org/custom-traces"),
    ],
)
def test_existing_task_repo(monkeypatch, tmp_path, bucket, expected):
    import yaml

    team = yaml.safe_load((run.HERE / "team.yaml").read_text())
    team["task"] = {"repo": "bob/tools", "revision": "tasks-branch", "selector": "example"}
    team["agents"]["count"] = team["workers"]["agents_per_worker"] = 2
    team["model"] = "bob/agent"
    team["bucket_id"] = bucket
    spec = tmp_path / "custom.yaml"
    spec.write_text(yaml.safe_dump(team))
    (tmp_path / "team.md").write_text((run.HERE / "team.md").read_text())
    tasks = tmp_path / "tasks"
    tasks.write_text('build\n{"task":"lint"}\n')
    monkeypatch.setattr("huggingface_hub.HfApi.whoami", Mock(return_value={"name": "alice"}))
    api = Mock()
    api.dataset_info.return_value.sha = "dataset-commit"
    monkeypatch.setattr(run, "HfApi", lambda: api)
    launch = Mock()
    monkeypatch.setattr(run, "run_cell", launch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--team",
            str(spec),
            "--tasks",
            str(tasks),
            "--output",
            str(tmp_path),
            "--namespace",
            "my-org",
        ],
    )
    run.main()
    api.dataset_info.assert_called_once_with("bob/tools", revision="tasks-branch")
    assert launch.call_count == 2
    cell, output, destination = launch.call_args.args
    assert cell["bucket_id"] == expected and cell["namespace"] == "my-org"
    assert cell["model"] == "bob/agent" and cell["agents"]["count"] == 2
    assert cell["task"] == {**team["task"], "selector": "lint"}
    assert (
        output == tmp_path / "lint"
        and destination == f"hf://buckets/{expected}/exports/dataset-commit/lint"
    )
    tasks.write_text("../bad")
    with pytest.raises(ValueError, match="Invalid task"):
        run.main()


@pytest.mark.parametrize("probe_status", [400, 413, 408, 429, 503, None])
def test_judge_startup(monkeypatch, tmp_path, capsys, probe_status):
    from huggingface_hub.errors import HfHubHTTPError

    from data import grade

    judge = Mock()

    def error(status):
        return HfHubHTTPError("failed", response=Mock(headers={}, status_code=status))

    sleep = Mock()
    monkeypatch.setattr(grade.time, "sleep", sleep)
    judge.chat_completion.side_effect = (
        error(probe_status) if probe_status else [error(429), error(503), Mock(), error(400)]
    )
    monkeypatch.setattr(grade, "InferenceClient", Mock(return_value=judge))
    reference = tmp_path / "reference"
    write_rows(reference, [PROBLEM])
    write_rows(
        tmp_path / "index.jsonl",
        [
            {"task": "train-001", "job": "j", "agent": "one", "trial": "t1", "answer": "wrong"},
            {"task": "train-001", "job": "j", "agent": "two", "trial": "t2", "answer": "4"},
        ],
    )
    output = tmp_path / "grades"
    output.write_text("prior")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grade.py",
            str(tmp_path),
            "--reference",
            str(reference),
            "--judge",
            "model",
            "--output",
            str(output),
        ],
    )
    if probe_status:
        with pytest.raises(
            SystemExit, match=rf"^Judge probe failed for model \(HTTP {probe_status}\)$"
        ):
            grade.main()
        retries = probe_status in {408, 429, 503}
        assert judge.chat_completion.call_count == (3 if retries else 1)
        assert [c.args[0] for c in sleep.call_args_list] == ([1, 2] if retries else [])
        assert output.read_text() == "prior"
    else:
        grade.main()
        assert judge.chat_completion.call_count == 4
        assert [c.args[0] for c in sleep.call_args_list] == [1, 2]
        assert "judge_failed=1" in capsys.readouterr().out
        assert [json.loads(line)["agent_correct"] for line in output.read_text().splitlines()] == [
            False,
            True,
        ]


def test_missing_reference(tmp_path):
    write_rows(
        tmp_path / "index.jsonl", [{"task": "missing", "trial": "t1", "job": "j", "agent": "a"}]
    )
    with pytest.raises(ValueError, match="--reference.*missing"):
        list(graded(tmp_path, {}))


@pytest.mark.parametrize("threshold", ["0", "-1", "nan", "inf"])
def test_positive_minimum(monkeypatch, tmp_path, threshold, capsys):
    from data import grade

    monkeypatch.setattr(
        sys, "argv", ["grade.py", str(tmp_path), "--min-reward", threshold, "--output", "out"]
    )
    with pytest.raises(SystemExit):
        grade.main()
    assert "--min-reward must be finite and positive" in capsys.readouterr().err


def test_generation_team_defaults_to_main(tmp_path, monkeypatch, capsys):
    tasks = tmp_path / "tasks"
    tasks.write_text("build")
    team = run.HERE / "team.yaml"
    monkeypatch.setattr(
        sys, "argv", ["run.py", "--tasks", str(tasks), "--team", str(team), "--dry-run"]
    )
    run.main()
    assert "your-username/smol-swarm-tasks@main | build" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--repo", "alice/builds"], "--repo and --revision"),
        (["--revision", "new"], "--repo and --revision"),
    ],
)
def test_generation_input_errors(extra, message, tmp_path, monkeypatch, capsys):
    tasks = tmp_path / "tasks"
    tasks.write_text("build")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--tasks",
            str(tasks),
            "--team",
            str(run.HERE / "team.yaml"),
            "--dry-run",
            *extra,
        ],
    )
    with pytest.raises(SystemExit):
        run.main()
    assert message in capsys.readouterr().err


def test_custom_training_dataset(monkeypatch, tmp_path, trace):
    monkeypatch.setattr("huggingface_hub.HfApi.whoami", Mock(return_value={"name": "alice"}))
    dataset = Mock()
    monkeypatch.setattr(to_messages, "training_dataset", lambda path: dataset)
    source = tmp_path / "input"
    write_rows(source, [trace])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "to_messages.py",
            str(source),
            "--output",
            str(tmp_path / "out"),
            "--push",
            "--dataset",
            "builds-sft",
            "--config",
            "verified",
        ],
    )
    to_messages.main()
    dataset.push_to_hub.assert_called_once_with(
        "alice/builds-sft", config_name="verified", split="train", private=False
    )


@pytest.mark.parametrize(
    "invalid_name",
    [
        'legion-tool message_board.post --json \'{"path": "/tmp/msg.txt"}\'\n</parameter>\n',
        'legion-tool message_board.read --json \'{"unread": true, "compact": true}\'\n</parameter>\n',
        "legion-tool message_board.read",
    ],
)
def test_reject_undeclared_calls_even_after_successful_board_read(trace, invalid_name):
    step = trace["steps"][1]
    step["tool_calls"][1].update(function_name=invalid_name, arguments={})
    step["observation"]["results"][0].update(
        content=f"Tool {invalid_name} not found", extra={"is_error": True}
    )
    with pytest.raises(ValueError, match="Undeclared tool"):
        training_example(trace)
    assert rejection(trace, encode, require_board=False) == "malformed_messages_or_tools"


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("bash", {}),
        ("bash", {"command": 42}),
        ("bash", {"command": "ls", "timeout": "30"}),
        ("bash", {"command": "pwd", "typo": True}),
        ("edit", {"path": "file", "edits": [{"oldText": "a"}]}),
        ("write", {"path": "file"}),
    ],
)
def test_invalid_arguments(trace, name, arguments):
    trace["steps"][1]["tool_calls"][1].update(function_name=name, arguments=arguments)
    assert rejection(trace, encode) == "malformed_messages_or_tools"


def test_exported_tool_schema(trace):
    trace["tools"] = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {"query": {"type": "string"}},
                },
            },
        },
        {"name": "write", "parameters": {}},
    ]
    assert rejection(trace, encode) == "malformed_messages_or_tools"  # bash absent
    call = trace["steps"][1]["tool_calls"][0]
    call["function_name"] = "search"
    assert rejection(trace, encode) == "malformed_messages_or_tools"  # query absent
    call["arguments"] = {"query": "legion-tool message_board.read"}
    assert rejection(trace, encode) == "no_board_activity"
    assert rejection(trace, encode, require_board=False) is None


@pytest.mark.parametrize(
    "reply",
    [
        {"extra": {"is_error": True}},
        {"exit_code": 1},
        {"content": "Tool legion-tool message_board.read not found"},
        {"content": "usage: legion-tool [-h]\nCommand exited with code 1"},
        {"content": "Execution failed"},
        {"content": "bash: legion-tool: command not found"},
        {"content": "/bin/bash: line 1: legion-tool: command not found"},
        {"content": '{"error": "could not read board"}\nok'},
    ],
)
def test_board_requires_successful_matching_response(trace, reply):
    trace["steps"][1]["observation"]["results"][1].update(reply)
    assert rejection(trace, encode) == "no_board_activity"
    assert rejection(trace, encode, require_board=False) is None


@pytest.mark.parametrize(
    "command, valid",
    [
        ("echo 'legion-tool message_board.read'", False),
        ("echo '{}' | legion-tool message_board.wait", True),
        ("/sbx/home/legion-tools/bin/legion-tool message_board.post --json '{}'", True),
        ("legion-tool message_board.read_other", False),
        ("VAR=value legion-tool message_board.read", True),
        ("timeout 60 legion-tool message_board.wait", True),
        ("env VAR=value legion-tool message_board.post", True),
        ("command legion-tool message_board.read", True),
        ("(legion-tool message_board.read)", True),
        ("out=$(legion-tool message_board.read)", True),
        ('bash -c "legion-tool message_board.read"', True),
        ("cat <<'EOF'\nlegion-tool message_board.read\nEOF", False),
        ("timeout 5 echo legion-tool message_board.read", False),
        ("echo 'out=$(legion-tool message_board.read)'", False),
    ],
)
def test_board_command(trace, command, valid):
    trace["steps"][1]["tool_calls"][0]["arguments"]["command"] = command
    assert rejection(trace, encode) == (None if valid else "no_board_activity")


@pytest.mark.parametrize("option", ["--repo", "--revision"])
def test_task_overrides_require_tasks_first(monkeypatch, capsys, option):
    monkeypatch.setattr(sys, "argv", ["run.py", "--problems", "problems.jsonl", option, "abc"])
    with pytest.raises(SystemExit):
        run.main()
    assert "require --tasks" in capsys.readouterr().err


def test_generation_busy_preserves_failed_tasks(monkeypatch, tmp_path):
    launch = Mock(
        side_effect=[
            ValueError("failed"),
            run.ControllerBusy("Controller busy. Registered swarms: prior"),
        ]
    )
    monkeypatch.setattr(run, "run_cell", launch)
    cells = run.plan(["bad", "blocked", "later"], "alice")
    with pytest.raises(
        SystemExit, match="Stopped at blocked.*Controller busy.*prior.*Failed tasks: bad"
    ):
        run.generate(cells, tmp_path, False, upload_id="upload-id")
    assert launch.call_count == 2


def test_heredoc_board_post(trace):
    command = """cat > /tmp/msg.txt <<'EOF'
I've verified the answer is 4.
EOF
legion-tool message_board.post --json '{"path": "/tmp/msg.txt"}'"""
    trace["steps"][1]["tool_calls"][0]["arguments"]["command"] = command
    assert rejection(trace, encode) is None


def test_quoted_board_message_is_not_a_shell_error(trace):
    reply = trace["steps"][1]["observation"]["results"][1]
    reply["content"] = json.dumps({"messages": ["I saw bash: sympy: command not found"]})
    assert rejection(trace, encode) is None


@pytest.mark.parametrize(
    "command",
    [
        "for i in $(seq 5); do legion-tool message_board.read; sleep 5; done",
        "if legion-tool message_board.read; then echo ok; fi",
        "if ! legion-tool message_board.read; then exit 1; fi",
        "while true; do legion-tool message_board.wait; done",
        "until legion-tool message_board.read; do sleep 5; done",
        'msg="$(legion-tool message_board.read)"',
        "msg=`legion-tool message_board.read`",
        "bash -lc 'legion-tool message_board.read'",
        "sh -e -c 'legion-tool message_board.post'",
        "{ legion-tool message_board.wait; }",
        "time legion-tool message_board.read",
        "timeout -k 5 60 legion-tool message_board.read",
        "env -i legion-tool message_board.read",
        "nohup legion-tool message_board.read",
        "exec legion-tool message_board.read",
        "xargs legion-tool message_board.post",
        "echo a#b; legion-tool message_board.read",
        "echo ${#arr[@]}; legion-tool message_board.read",
        "curl https://example.org/#x && legion-tool message_board.read",
        'echo "use cat <<EOF to write"\nlegion-tool message_board.read',
        "# example <<EOF\nlegion-tool message_board.read",
        "echo $(( 1 << 2 ))\nlegion-tool message_board.read",
        "cat <<\\EOF\nI've verified it.\nEOF\nlegion-tool message_board.post",
        "cat <<'E O F'\nI've verified it.\nE O F\nlegion-tool message_board.post",
    ],
)
def test_board_shell_syntax(command):
    assert clean_collab.board_command(command)


@pytest.mark.parametrize(
    "command",
    [
        "# legion-tool message_board.read",
        "echo ok # ; legion-tool message_board.read",
        "echo 'msg=$(legion-tool message_board.read)'",
        "cat <<\\EOF\nlegion-tool message_board.read\nEOF",
        "bash -lc 'echo legion-tool message_board.read'",
        "timeout -k 5 60 echo legion-tool message_board.read",
    ],
)
def test_board_mentions_are_not_invocations(command):
    assert not clean_collab.board_command(command)


def test_board_failure_patterns_are_line_local():
    assert not clean_collab.board_failed("\n" * MAX_LENGTH)
    assert not clean_collab.board_failed("Tool ready\nmessage not found")
    assert not clean_collab.board_failed('{"messages": [{"error": "quoted by teammate"}]}')
    assert clean_collab.board_failed('  {\n  "error": "failed"\n}  ')
    assert clean_collab.board_failed('notice\n  {"error": "failed"}\nfinished')


@pytest.mark.parametrize("options,owner", [([], "your-username"), (["--namespace", "org"], "org")])
def test_generation_preview(monkeypatch, tmp_path, capsys, options, owner):
    monkeypatch.setattr(run, "HfApi", Mock(side_effect=AssertionError))
    monkeypatch.setattr("huggingface_hub.HfApi.whoami", Mock(side_effect=AssertionError))
    tasks = tmp_path / "tasks"
    tasks.write_text("build")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--dry-run",
            "--tasks",
            str(tasks),
            "--repo",
            "builds",
            "--revision",
            "tasks-branch",
            *options,
        ],
    )
    run.main()
    output = capsys.readouterr().out
    assert f"{owner}/builds@tasks-branch" in output
    assert f"hf://buckets/{owner}/smol-swarm-traces/exports/tasks-branch/build" in output
