"""Preview rule-based routing for a one-shot Hermes query (Hermes v0.22.2).

Use an operator-owned JSON rules file:
{"version":1,"routes":[{"skill":"data-aggregation",
"requires":["paid orders","sum"]}]}
Give the query on stdin. Only --run starts Hermes and its configured model.
No route is applied when zero or multiple distinct skills match.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

_MAX_RULE_BYTES = 64 * 1024
_MAX_QUERY_BYTES = 32 * 1024
_SKILL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}(?:/[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}){0,3}")
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def words(value: str) -> str:
    return " ".join(_WORDS.findall(value.casefold()))


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def load_routes(path: Path) -> tuple[tuple[str, tuple[str, ...]], ...]:
    with path.open("rb") as stream:
        data = stream.read(_MAX_RULE_BYTES + 1)
    if len(data) > _MAX_RULE_BYTES:
        raise ValueError("rules file too large")
    spec = json.loads(data, object_pairs_hook=_unique)
    if (not isinstance(spec, dict) or set(spec) != {"version", "routes"}
            or type(spec["version"]) is not int or spec["version"] != 1):
        raise ValueError("unsupported route format")
    entries = spec["routes"]
    if not isinstance(entries, list) or len(entries) > 64:
        raise ValueError("expected up to 64 routes")
    rules = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"skill", "requires"}:
            raise ValueError("each route needs skill and requires")
        skill, required = entry["skill"], entry["requires"]
        if not isinstance(skill, str) or not _SKILL.fullmatch(skill):
            raise ValueError("invalid skill name")
        if (not isinstance(required, list) or not 2 <= len(required) <= 8
                or any(not isinstance(x, str) or len(x) > 120 for x in required)):
            raise ValueError("use two to eight short phrases")
        phrases = tuple(words(x) for x in required)
        if any(not x for x in phrases) or len(set(phrases)) != len(phrases):
            raise ValueError("phrases must be unique after normalization")
        rules.append((skill, phrases))
    return tuple(rules)


def choose(query: str, routes: tuple[tuple[str, tuple[str, ...]], ...]) -> tuple[str | None, str]:
    haystack = f" {words(query)} "
    matches = {skill for skill, required in routes if all(f" {term} " in haystack for term in required)}
    if len(matches) == 1:
        return next(iter(matches)), "matched"
    return None, "ambiguous" if matches else "no_match"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="explicitly launch Hermes with the current profile")
    parser.add_argument("--hermes-bin", default="hermes", help="trusted Hermes executable")
    args = parser.parse_args(argv)
    try:
        routes = load_routes(args.rules)
        raw = sys.stdin.buffer.read(_MAX_QUERY_BYTES + 1)
        if len(raw) > _MAX_QUERY_BYTES or not raw.strip():
            raise ValueError("query size")
        query = raw.decode("utf-8")
    except (OSError, ValueError, RecursionError):
        parser.error("invalid rules or query; use bounded UTF-8 input")
    skill, reason = choose(query, routes)
    if not args.run:
        print(json.dumps({"skill": skill, "reason": reason, "ran_hermes": False}))
        return 0
    cmd = [args.hermes_bin, "chat", "--oneshot", "--query-file", "-"]
    if skill:
        cmd.extend(["--skills", skill])
    try:
        return subprocess.run(cmd, input=raw, check=False).returncode
    except OSError:
        parser.exit(2, "Could not launch the Hermes executable.\n")


if __name__ == "__main__":
    raise SystemExit(main())
