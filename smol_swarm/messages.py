"""Convert Harbor ATIF chat steps to TRL tool conversations without flattening calls."""

import json
from functools import cache
from pathlib import Path

from legion.harbor.config import PI_VERSION
from legion.harbor.spec import Spec

from smol_swarm import ROOT, rows

# createCodingToolDefinitions("/app") and buildSystemPrompt from Pi (see pi.LICENSE).
PI = json.loads(Path(__file__).with_name("pi.json").read_text())


@cache
def defaults():
    """Check the pinned Pi version and recover the Harbor prompt extension."""
    if PI_VERSION != PI["version"]:
        raise ValueError("Refresh the Pi tool schemas for the installed Legion version")
    spec = Spec.load(
        ROOT / "data/generate/team.yaml",
        env={"HF_NAMESPACE": "offline", "BOARD_SPACE": "offline", "TRAIN_REVISION": "0" * 40},
    )
    return {t["name"]: t for t in PI["tools"]}, turn_budget(spec.limits.agent_max_turns)


def turn_budget(turns):
    return (
        (
            f"You have a hard budget of {turns} model turns. "
            "Complete the task and provide your final answer within that budget."
        )
        if turns
        else ""
    )


def context(path, trajectory):
    """Recover Pi's leading system declaration omitted from Harbor's ATIF steps."""
    agent = trajectory.get("agent") or {}
    tools = agent.get("tool_definitions") or []
    for source in (trajectory, trajectory.get("extra"), agent.get("extra")):
        prompt = (source or {}).get("system_prompt") or (source or {}).get("systemPrompt")
        if prompt:
            return {"system_prompt": prompt, "tools": tools}
    for session in sorted((path.parent / "pi/sessions").glob("*.jsonl")):
        events = rows(session)
        header = next(events, {})
        if trajectory.get("session_id") and header.get("id") != trajectory["session_id"]:
            continue
        for event in events:
            message = event.get("message") or {}
            if message.get("role") == "system":
                parts = [text(message.get("content", "")), *message.get("sections", {}).values()]
                return {
                    "system_prompt": "\n\n".join(filter(None, parts)),
                    "tools": message.get("toolsAdded") or tools,
                }
            if message.get("role") == "assistant":
                break
    return {"tools": tools}


def training_example(row, *, chat=None, settings=None):
    """Build exactly the two columns consumed by TRL and the length filter."""
    if chat is None:
        chat = messages(row["steps"])
    if not chat or chat[0]["role"] != "system":
        chat.insert(
            0, {"role": "system", "content": text(row.get("system_prompt") or PI["system_prompt"])}
        )
    definitions, budget = settings or defaults()
    if "agent_max_turns" in row:
        budget = turn_budget(row["agent_max_turns"])
    if budget and budget not in chat[0]["content"]:
        chat[0]["content"] += "\n\n" + budget
    tools = definitions.copy()
    for tool in row.get("tools") or []:
        function = tool.get("function", tool)
        if function.get("name") in tools and "parameters" in function:
            tools[function["name"]] = {
                k: function[k] for k in ("name", "description", "parameters") if k in function
            }
    return {
        "messages": chat,
        "tools": [{"type": "function", "function": t} for t in tools.values()],
    }


def text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(
        isinstance(part, dict) and part.get("type") == "text" for part in value
    ):
        return "\n".join(part["text"] for part in value)
    raise ValueError("Only text trajectories are supported")


def messages(steps):
    result = []
    seen = set()
    for step in steps:
        event = (step.get("extra") or {}).get("pi_event_type")
        if event in {"compaction", "branch_summary"}:
            continue
        role = {"system": "system", "user": "user", "agent": "assistant"}[step["source"]]
        if role == "system" and (result or event == "custom_message"):
            # Later notices are input context. Qwen only allows a leading system turn.
            role = "user"
        message = {"role": role, "content": text(step["message"])}
        result.append(message)
        calls = step.get("tool_calls") or []
        observations = (step.get("observation") or {}).get("results") or []
        if len(calls) != len(observations) or (calls and role != "assistant"):
            raise ValueError("Unmatched tool call or response")
        if step.get("reasoning_content"):
            message["reasoning_content"] = step["reasoning_content"]
        if not calls:
            if not message["content"].strip():
                raise ValueError("Empty message")
            continue
        replies = {obs["source_call_id"]: obs for obs in observations}
        message["tool_calls"] = []
        for call in calls:
            key = call["tool_call_id"]
            name = call["function_name"]
            if not key or key in seen or not name or not isinstance(call["arguments"], dict):
                raise ValueError("Invalid tool call")
            seen.add(key)
            message["tool_calls"].append(
                {
                    "id": key,
                    "type": "function",
                    "function": {"name": name, "arguments": call["arguments"]},
                }
            )
            result.append(
                {
                    "role": "tool",
                    "tool_call_id": key,
                    "name": name,
                    "content": text(replies[key]["content"]),
                }
            )
    return result
