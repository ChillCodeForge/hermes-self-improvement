"""Audit saved Hermes trajectories offline; never run Hermes or contact a model."""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from collections import Counter
from pathlib import Path
from typing import BinaryIO

from .errors import IntegrityError
from .hermes_runner import parse_trajectory_record
from .skill_use import MAX_SKILL_NAME_CHARS

MAX_ROW_BYTES = 8 * 1024 * 1024
MAX_INPUT_BYTES = 256 * 1024 * 1024
MAX_INPUT_FILES = 32
_MAX_ALIASES = 16
_DECODER = json.JSONDecoder()


def _blocks(turn: str, tag: str) -> Iterator[dict | None]:
    """Parse JSON before the closing tag, even if the tag occurs inside JSON."""
    opening, closing = f"<{tag}>", f"</{tag}>"
    cursor = 0
    while (start := turn.find(opening, cursor)) != -1:
        cursor = start + len(opening)
        while cursor < len(turn) and turn[cursor].isspace():
            cursor += 1
        try:
            body, end = _DECODER.raw_decode(turn, cursor)
        except (ValueError, RecursionError):
            yield None
            continue
        while end < len(turn) and turn[end].isspace():
            end += 1
        if not turn.startswith(closing, end):
            yield None
            continue
        cursor = end + len(closing)
        yield body if isinstance(body, dict) else None


def _target_call(call: dict | None, targets: frozenset[str]) -> bool:
    if not call or call.get("name") != "skill_view":
        return False
    arguments = call.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):
            return False
    if not isinstance(arguments, dict):
        return False
    name = arguments.get("name")
    # A linked-file request does not prove the skill instructions were read.
    return (isinstance(name, str) and name.strip() in targets
            and not arguments.get("file_path"))


def _skill_receipt(response: dict | None, targets: frozenset[str]) -> bool:
    if not response or response.get("name") != "skill_view":
        return False
    result = response.get("content")
    if not isinstance(result, dict) or result.get("success") is not True:
        return False
    name, content = result.get("name"), result.get("content")
    return isinstance(name, str) and name in targets and isinstance(content, str) and bool(content.strip())


def _confirmed(calls: list[dict | None], replies: list[dict | None], targets: frozenset[str]) -> bool:
    # Hermes v0.22.2 retains result IDs but omits call IDs. Only a one-to-one
    # group is unambiguous in that format; never match a parallel group by name.
    if (len(calls) == len(replies) == 1 and calls[0]
            and "id" not in calls[0]):
        return _target_call(calls[0], targets) and _skill_receipt(replies[0], targets)
    call_ids = Counter(call["id"] for call in calls if call and isinstance(call.get("id"), str))
    reply_ids = Counter(reply["tool_call_id"] for reply in replies
                        if reply and isinstance(reply.get("tool_call_id"), str))
    pending = {call["id"] for call in calls if call and isinstance(call.get("id"), str)
               and call["id"] and call_ids[call["id"]] == 1 and _target_call(call, targets)}
    return any(reply and isinstance(key := reply.get("tool_call_id"), str)
               and key in pending and reply_ids[key] == 1 and _skill_receipt(reply, targets)
               for reply in replies)


def classify(record: dict, targets: frozenset[str]) -> str:
    parsed = parse_trajectory_record(record)
    requested = targets.intersection(parsed.skills_viewed)
    if requested:
        calls: list[dict | None] = []
        replies: list[dict | None] = []
        for turn in record["conversations"]:
            if turn["from"] == "tool":
                if calls:
                    replies.extend(_blocks(turn["value"], "tool_response"))
                continue
            if calls and _confirmed(calls, replies, targets):
                return "confirmed"
            calls = list(_blocks(turn["value"], "tool_call")) if turn["from"] == "gpt" else []
            replies = []
        return "confirmed" if calls and _confirmed(calls, replies, targets) else "requested_unconfirmed"
    if parsed.partial or not parsed.completed or not parsed.assistant_turns:
        return "unobserved"
    return "no_request"


def audit(stream: BinaryIO, targets: frozenset[str]) -> dict[str, int | bool]:
    counts: Counter[str] = Counter()
    consumed = 0
    capped = False
    while row := stream.readline(MAX_ROW_BYTES + 1):
        consumed += len(row)
        if consumed > MAX_INPUT_BYTES:
            capped = True
            break
        if len(row) > MAX_ROW_BYTES:
            counts["malformed"] += 1
            while row and not row.endswith(b"\n"):
                row = stream.readline(MAX_ROW_BYTES + 1)
                consumed += len(row)
                if consumed > MAX_INPUT_BYTES:
                    capped = True
                    break
            if capped:
                break
            continue
        if not row.strip():
            continue
        try:
            record = json.loads(row)
            counts[classify(record, targets)] += 1
        except (ValueError, RecursionError, IntegrityError):
            counts["malformed"] += 1
    return {
        name: counts[name]
        for name in ("confirmed", "requested_unconfirmed", "no_request", "unobserved", "malformed")
    } | {"input_limit_reached": capped}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Use --skill more than once for aliases. JSON contains counts only, not file paths, "
        "prompts or tool output. A missing receipt is not a failed load. "
        "This diagnostic cannot supply promotion evidence."
    ))
    parser.add_argument("--skill", action="append", required=True, help="exact skill name or alias")
    parser.add_argument("trajectory", nargs="+", type=Path, help="saved Hermes trajectories.jsonl file(s)")
    args = parser.parse_args(argv)
    targets = frozenset(value.strip() for value in args.skill)
    if len(args.skill) > _MAX_ALIASES or any(not name or len(name) > MAX_SKILL_NAME_CHARS for name in targets):
        parser.error(f"provide at most {_MAX_ALIASES} nonempty skill names, up to {MAX_SKILL_NAME_CHARS} chars")
    if len(args.trajectory) > MAX_INPUT_FILES:
        parser.error(f"provide at most {MAX_INPUT_FILES} files")
    reports = []
    for path in args.trajectory:
        if not path.is_file():
            parser.error("each input must be a readable regular file")
        try:
            with path.open("rb") as stream:
                reports.append(audit(stream, targets))
        except OSError:
            parser.error("an input file could not be read")
    print(json.dumps({"diagnostic_only": True, "files_in_input_order": reports}, indent=2))
    return int(any(report["malformed"] or report["input_limit_reached"] for report in reports))


if __name__ == "__main__":
    raise SystemExit(main())
