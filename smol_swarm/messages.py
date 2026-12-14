"""Convert Harbor ATIF chat steps to TRL tool conversations without flattening calls."""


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
        role = {"system": "system", "user": "user", "agent": "assistant"}[step["source"]]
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
