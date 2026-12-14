"""Exercise task preparation, grading, filtering and message serialization offline."""

import json
import tomllib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from harbor.models.task.config import TaskConfig

from data.filter.clean_collab import MAX_LENGTH, rejection
from data.filter.decontaminate import disjoint, normalize
from data.generate.run import write_task
from data.grade import equivalent, graded
from data.to_messages import convert, training_dataset
from smol_swarm import BENCHMARKS, write_rows
from smol_swarm.messages import messages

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


def encode(chat):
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
    a, b = list(graded(tmp_path, {"train-001": PROBLEM}))
    assert a["steps"] == trace["steps"] and a["agent_correct"] and not a["team_correct"]
    assert not b["agent_correct"] and not b["team_correct"]


def test_judge():
    judge = Mock()
    assert equivalent("?", " 0 ", 0, judge)
    assert not equivalent("?", None, 0, judge)
    judge.chat_completion.assert_not_called()
    reply = SimpleNamespace(content="YES")
    judge.chat_completion.return_value.choices = [SimpleNamespace(message=reply)]
    assert equivalent("?", "2/4", "1/2", judge)
    reply.content = "unclear"
    with pytest.raises(ValueError, match="verdict"):
        equivalent("?", "2/4", "1/2", judge)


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
        rejection(trace, lambda _: {"input_ids": [1], "assistant_masks": [0]})
        == "no_supervised_tokens"
    )


def test_decontaminate():
    same = {"problem": r"Find \(X + Y\)"}
    other = {"problem": "Find x-y"}
    assert list(disjoint([same, other, {"problem": "Find x+y"}], ["Find x+y"])) == [other]
    assert normalize("Ａ") == "a"


def test_conversation_roundtrip(tmp_path, trace):
    write_rows(tmp_path / "kept.jsonl", [trace])
    write_rows(tmp_path / "chat.jsonl", convert(tmp_path / "kept.jsonl"))
    dataset = training_dataset(tmp_path / "chat.jsonl")
    chat = dataset[0]["messages"]
    assert chat == messages(trace["steps"])
    assert [m["role"] for m in chat] == ["user", "assistant", "tool", "tool", "assistant"]
    assert chat[2]["tool_call_id"] == "a" and chat[2]["content"] == "I got four"
    assert chat[3]["tool_call_id"] == "b" and chat[3]["content"] == "ok"
    assert set(dataset.column_names) == {"messages"}
