"""Keep correct collaborative Trials after seven hygiene checks and tokenization."""

import argparse
import json
import re
import shlex
from collections import Counter
from pathlib import Path

import tree_sitter_bash
from jinja2 import TemplateError
from tree_sitter import Language, Parser, Query, QueryCursor

from smol_swarm import BENCHMARKS, model_id_or_path, rows, write_rows
from smol_swarm.messages import defaults, text, training_example

MAX_LENGTH = 131072
BOARD = {"message_board.read", "message_board.post", "message_board.wait"}
BASH = Language(tree_sitter_bash.language())
COMMANDS = Query(BASH, "(command name: (command_name)) @command")
WRAPPERS = {"command", "env", "exec", "nohup", "time", "timeout", "xargs"}
FAILED = re.compile(
    r"^[ \t]*(?:Tool [^\n]*? not found|(?:legion-tool: )?error:|execution failed|"
    r"(?:\S*/)?bash: [^\n]*: command not found[ \t]*$|"
    r"command (?:failed|timed out|exited with (?:status|code) [1-9]))",
    re.IGNORECASE | re.MULTILINE,
)


def invokes_board(command, *, nested):
    """Inspect the argv of one simple command, including common launcher prefixes."""
    words = shlex.shlex(command, posix=True)
    words.whitespace_split = True
    words.commenters = ""  # Bash syntax already separated the comments.
    word = next(words, "")
    while (name := Path(word).name) in WRAPPERS:
        word = next(words, "")
        while word.startswith("-"):
            if word in {"-k", "--kill-after", "-s", "--signal", "-u", "-I", "-n", "-P"}:
                next(words, None)
            word = next(words, "")
        if name == "timeout":
            word = next(words, "")  # skip the duration
        if name == "env":
            while re.match(r"[a-zA-Z_]\w*=", word):
                word = next(words, "")
    if name in {"bash", "sh"} and not nested:
        for flag in words:
            if not flag.startswith("-"):
                break
            if flag[1:].isalpha() and "c" in flag:
                return board_command(next(words, ""), nested=True)
    return name == "legion-tool" and next(words, None) in BOARD


def board_command(command, *, nested=False):
    """Parse Bash without execution. Only command nodes can count as board calls."""
    if not isinstance(command, str) or "legion-tool" not in command:
        return False
    source = command.encode()
    root = Parser(BASH).parse(source).root_node
    for node in QueryCursor(COMMANDS).captures(root).get("command", []):
        # Start after any variable assignments. Substitutions have their own command nodes.
        start = node.child_by_field_name("name").start_byte
        try:
            if invokes_board(source[start : node.end_byte].decode(), nested=nested):
                return True
        except ValueError:
            continue  # Bad quoting in one command does not invalidate later commands.
    return False


def json_error(output):
    if not output.startswith("{"):
        return False
    try:
        result = json.loads(output)
    except (ValueError, RecursionError):
        return False
    return isinstance(result, dict) and "error" in result


def board_failed(content):
    # A pipe can hide the runner's exit status and pretty-print its JSON error.
    output = content.strip()
    if FAILED.search(output) or json_error(output):
        return True
    return "\n" in output and any(json_error(line.lstrip()) for line in output.splitlines())


def board_activity(steps):
    for step in steps:
        calls = step.get("tool_calls") or []
        if not calls or (step.get("extra") or {}).get("pi_event_type") in {
            "compaction",
            "branch_summary",
        }:
            continue
        replies = {obs["source_call_id"]: obs for obs in step["observation"]["results"]}
        for call in calls:
            if call["function_name"] != "bash" or not board_command(
                call["arguments"].get("command")
            ):
                continue
            reply = replies[call["tool_call_id"]]
            if any(
                meta.get("is_error") or meta.get("exit_code")
                for meta in (reply, reply.get("extra") or {})
            ):
                continue
            if not board_failed(text(reply["content"])):
                return True
    return False


def rejection(row, encode, limit=MAX_LENGTH, *, settings=None, require_board=True):
    """Return the first exclusion reason, or None to retain the complete trajectory."""
    if row["failed"]:
        return "failed_trial"
    if row.get("grader") != "harbor" and (
        not row.get("problem", "").strip()
        or row.get("answer") is None
        or not str(row["answer"]).strip()
    ):
        return "missing_problem_or_answer"
    try:
        example = training_example(row, settings=settings)
    except (KeyError, ValueError, TypeError, AttributeError):
        return "malformed_messages_or_tools"
    chat = example["messages"]
    roles = [m["role"] for m in chat if m["role"] != "system"]
    if not roles or roles[0] != "user" or "assistant" not in roles:
        return "missing_dialogue"
    if roles[-1] not in ("assistant", "tool"):
        return "unfinished_turn"
    if "[redacted]" in json.dumps(example).lower():
        return "redacted_content"
    actions = [m for m in chat if m["role"] == "assistant"]
    if any(
        a == b == c and not a.get("tool_calls")
        for a, b, c in zip(actions, actions[1:], actions[2:], strict=False)
    ):
        return "repetition"
    if not row["agent_correct"]:
        return "incorrect_agent"
    if require_board and not board_activity(row["steps"]):
        return "no_board_activity"
    try:
        encoded = encode(chat, tools=example["tools"])
    except (TemplateError, ValueError, TypeError, KeyError, IndexError):
        return "template_error"
    if len(encoded["input_ids"]) > limit:
        return "too_long"
    if not any(encoded["assistant_masks"]):
        return "no_supervised_tokens"
    return None


def encoder(model=BENCHMARKS["model"], revision=BENCHMARKS["revision"]):
    from transformers import AutoTokenizer

    from smol_swarm.templates import set_training_template

    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path(model), revision=revision)
    set_training_template(tokenizer)
    return lambda chat, tools: tokenizer.apply_chat_template(
        chat,
        tools=tools,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--model", help="Training tokenizer on the Hub")
    parser.add_argument("--model-revision")
    parser.add_argument(
        "--allow-no-board", action="store_true", help="Allow other collaboration tools"
    )
    args = parser.parse_args()
    if bool(args.model) != bool(args.model_revision):
        parser.error("Supply both --model and --model-revision")
    if args.max_length < 1:
        parser.error("Maximum length must be positive")
    settings = defaults()
    encode = encoder(args.model, args.model_revision) if args.model else encoder()
    counts = Counter()

    def retained():
        for row in rows(args.input):
            reason = rejection(
                row,
                encode,
                args.max_length,
                settings=settings,
                require_board=not args.allow_no_board,
            )
            counts[reason or "kept"] += 1
            if not reason:
                yield row

    write_rows(args.output, retained())
    print(dict(counts))


if __name__ == "__main__":
    main()
