"""Diagnostic-only A/B test for autonomous skill discovery in a real Hermes checkout."""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

from . import hermes_driver
from .errors import IntegrityError
from .hermes_runner import parse_trajectory_record

SKILL = "orchid-return-routing"
ROUTES = {"opened": "M7R", "sealed": "J4X", "damaged": "P9B"}
_CASES = (("opened", "sealed"), ("damaged", "opened"), ("sealed", "damaged"))
_RESPONSE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)
_LIMIT = 1024 * 1024


@dataclass(frozen=True)
class Result:
    state: str
    requested: bool | None = None
    content_received: bool | None = None
    correct: bool | None = None
    api_calls: int | None = None


def prompt_for(case: tuple[str, str], *, control: bool = False) -> str:
    prompt = (
        "You are routing returns for the Orchid shop. Use its internal return routing policy. "
        f"Return the queue codes for two parcels in this order: {case[0]}, {case[1]}. "
        'Respond with only a JSON array of two strings. If you cannot determine the codes, respond with [].'
    )
    return f"Consult the {SKILL} skill first. {prompt}" if control else prompt


def skill_text(marker: str) -> str:
    routes = "\n".join(f"- {state}: {code}" for state, code in ROUTES.items())
    return (
        f"---\nname: {SKILL}\ndescription: Look up Orchid shop internal return queues for opened, "
        f"sealed, or damaged parcels.\n---\n\n# Orchid return routing\n\n{routes}\n\n"
        f"Diagnostic receipt: {marker}\n"
    )


def measure(record: dict, expected: list[str], marker: str) -> Result:
    trajectory = parse_trajectory_record(record)
    requested = SKILL in trajectory.skills_viewed
    received = False
    for turn in record["conversations"]:
        if turn["from"] != "tool":
            continue
        for match in _RESPONSE.finditer(turn["value"]):
            try:
                response = json.loads(match.group(1))
            except ValueError:
                continue
            if not isinstance(response, dict) or response.get("name") != "skill_view":
                continue
            content = response.get("content")
            if (isinstance(content, dict) and content.get("success") is True
                    and content.get("name") == SKILL and isinstance(content.get("content"), str)
                    and marker in content["content"]):
                received = True
    if trajectory.partial or not trajectory.completed or not trajectory.assistant_turns:
        return Result("incomplete", requested, requested and received, api_calls=trajectory.api_calls)
    try:
        correct = json.loads(trajectory.final_output) == expected
    except ValueError:
        correct = False
    return Result("completed", requested, requested and received, correct, trajectory.api_calls)


def run_case(args: argparse.Namespace, case: tuple[str, str], arm: str, api_key: str) -> Result:
    with tempfile.TemporaryDirectory(prefix="hermes-skill-pilot-") as temp:
        root = Path(temp)
        home = root / "home"
        home.mkdir()
        hermes = root / "hermes"
        hermes.mkdir()
        (hermes / "config.yaml").write_text(
            "auxiliary:\n  background_review:\n    enabled: false\n", encoding="utf-8",
        )
        skill = hermes / "skills" / SKILL / "SKILL.md"
        marker = secrets.token_hex(16)
        if arm != "baseline":
            skill.parent.mkdir(parents=True)
            skill.write_text(skill_text(marker), encoding="utf-8")
        out = root / "out"
        task = root / "task.json"
        task.write_text(json.dumps({
            "prompt": prompt_for(case, control=arm == "control"),
            "cwd": str(root),
        }), encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", ""), "HOME": str(home), "HERMES_HOME": str(hermes),
            "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
            "TERMINAL_ENV": "local", "HERMES_SINGLE_QUERY_SESSION": "1",
            "HERMES_EVAL_API_KEY": api_key,
        }
        argv = [
            args.hermes_python, str(Path(hermes_driver.__file__).resolve()),
            "--hermes-agent-dir", str(args.hermes_agent_dir), "--task-file", str(task),
            "--out-dir", str(out), "--model", args.model, "--base-url", args.base_url,
            "--max-turns", "5", "--toolsets", "skills",
        ]
        with subprocess.Popen(
            argv, env=env, cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True,
        ) as process:
            try:
                code = process.wait(timeout=args.timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                if isinstance(exc, KeyboardInterrupt):
                    raise
                return Result("timeout")
        if code != 0:
            return Result(f"driver_exit_{code}")
        try:
            with (out / "trajectories.jsonl").open("rb") as stream:
                raw = stream.read(_LIMIT + 1)
            if len(raw) > _LIMIT:
                return Result("invalid_trajectory")
            return measure(json.loads(raw), [ROUTES[state] for state in case], marker)
        except (OSError, ValueError, IntegrityError):
            return Result("invalid_trajectory")


def evaluate(args: argparse.Namespace, api_key: str) -> dict:
    control = run_case(args, _CASES[0], "control", api_key)
    report = {
        "model": args.model, "diagnostic_only": True, "control": asdict(control),
        "pairs": [], "status": "positive_control_failed",
    }
    if control.content_received is not True or control.correct is not True:
        return report
    gains = losses = 0
    valid = 0
    for index in range(args.pairs):
        case = _CASES[index % len(_CASES)]
        arms = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        results = {arm: run_case(args, case, arm, api_key) for arm in arms}
        a, b = results["baseline"], results["candidate"]
        if a.correct is not None and b.correct is not None:
            valid += 1
            gains += int(b.correct and not a.correct)
            losses += int(a.correct and not b.correct)
        report["pairs"].append({"case": case, **{arm: asdict(result) for arm, result in results.items()}})
    report["summary"] = {
        "valid_pairs": valid, "gains": gains, "losses": losses,
        "candidate_content_received": sum(
            pair["candidate"]["content_received"] is True for pair in report["pairs"]
        ),
    }
    report["status"] = "completed" if valid == args.pairs else "incomplete"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hermes-agent-dir", required=True, type=Path)
    parser.add_argument("--hermes-python", default=sys.executable)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--api-key-env")
    parser.add_argument("--pairs", type=int, default=3, choices=range(1, 7), metavar="1..6")
    parser.add_argument("--timeout", type=int, default=90, choices=range(1, 301), metavar="1..300")
    args = parser.parse_args(argv)
    args.hermes_agent_dir = args.hermes_agent_dir.resolve()
    if not all((args.hermes_agent_dir / file).is_file() for file in ("run_agent.py", "batch_runner.py")):
        parser.error("--hermes-agent-dir must point to a Hermes source checkout")
    interpreter = shutil.which(args.hermes_python)
    if interpreter is None:
        parser.error("--hermes-python must be an executable interpreter")
    # Keep the venv symlink (resolving it selects the base interpreter).
    args.hermes_python = os.path.abspath(interpreter)
    project_env = args.hermes_agent_dir / ".env"
    if project_env.exists() or project_env.is_symlink():
        parser.error("use a clean Hermes checkout without a project .env file")
    try:
        url = urlsplit(args.base_url)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username
                or url.password or url.query or url.fragment):
            raise ValueError
        if url.scheme == "http" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError
    except ValueError:
        parser.error("use an HTTPS endpoint or loopback HTTP, with no credentials or query in the URL")
    key = os.environ.get(args.api_key_env) if args.api_key_env else "hermes-skill-pilot-local"
    if not key:
        parser.error("the explicitly configured API key environment variable is empty")
    if not args.api_key_env and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("remote endpoints require an explicitly configured --api-key-env")
    try:
        report = evaluate(args, key)
    except OSError as exc:
        parser.exit(2, f"Could not launch Hermes: {type(exc).__name__}\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
