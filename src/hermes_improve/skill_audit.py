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
from .skill_use import MAX_SKILL_NAME_CHARS, skill_loads

MAX_ROW_BYTES = 8 * 1024 * 1024
MAX_INPUT_BYTES = 256 * 1024 * 1024
MAX_INPUT_FILES = 32
_MAX_ALIASES = 16
_RESPONSE_OPEN = "<tool_response>"
_RESPONSE_CLOSE = "</tool_response>"
_DECODER = json.JSONDecoder()


def _receipts(turn: str) -> Iterator[str]:
    """Read JSON before the closing tag (which may also appear inside skill text)."""
    cursor = 0
    while (start := turn.find(_RESPONSE_OPEN, cursor)) != -1:
        cursor = start + len(_RESPONSE_OPEN)
        while cursor < len(turn) and turn[cursor].isspace():
            cursor += 1
        try:
            response, end = _DECODER.raw_decode(turn, cursor)
        except (ValueError, RecursionError):
            continue
        close = end
        while close < len(turn) and turn[close].isspace():
            close += 1
        if not turn.startswith(_RESPONSE_CLOSE, close):
            continue
        cursor = close + len(_RESPONSE_CLOSE)
        if isinstance(response, dict) and response.get("name") == "skill_view":
            result = response.get("content")
            if isinstance(result, dict) and result.get("success") is True:
                name, content = result.get("name"), result.get("content")
                if isinstance(name, str) and isinstance(content, str) and content.strip():
                    yield name


def classify(record: dict, targets: frozenset[str]) -> str:
    parsed = parse_trajectory_record(record)
    requested = targets.intersection(parsed.skills_viewed)
    if requested:
        # Match only tool-role receipts. Failed requests, missing replies and old
        # response formats are not proof that the content reached the agent.
        pending = False
        for turn in record["conversations"]:
            if turn["from"] == "gpt":
                pending = bool(targets.intersection(skill_loads((turn,))[0]))
            elif turn["from"] == "tool":
                if pending and any(name in targets for name in _receipts(turn["value"])):
                    return "confirmed"
            else:
                pending = False
        return "requested_unconfirmed"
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
