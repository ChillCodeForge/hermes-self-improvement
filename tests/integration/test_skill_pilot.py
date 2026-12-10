"""Exercise the CLI through the production driver using a fake Hermes checkout."""
import json
import subprocess
import sys

from hermes_improve.skill_pilot import SKILL, measure, prompt_for


def fake_checkout(tmp_path, *, read_skill):
    (tmp_path / "batch_runner.py").write_text(
        "def _prepare_container_image(*args): return None\n"
        "def _extract_tool_stats(*args): return {}\n"
        "def _normalize_tool_stats(*args): return {}\n"
    )
    (tmp_path / "run_agent.py").write_text(f"""
import json
import os
from pathlib import Path

class AIAgent:
    def __init__(self, **kwargs):
        assert kwargs["enabled_toolsets"] == ["skills"]
        assert kwargs["skip_context_files"] and kwargs["skip_memory"]
        assert kwargs["api_key"] == "pilot-test-key"
        assert not list(Path.home().iterdir())
        assert not os.getenv("PILOT_UNUSED_SECRET")
    def run_conversation(self, prompt, **kwargs):
        name = {SKILL!r}
        path = Path(os.environ["HERMES_HOME"]) / "skills" / name / "SKILL.md"
        turns = [{{"from": "human", "value": prompt}}]
        answer = []
        if path.exists() and ({read_skill!r} or prompt.startswith("Consult")):
            text = path.read_text()
            call = {{"name": "skill_view", "arguments": {{"name": name}}}}
            result = {{"name": "skill_view", "content": {{"success": True, "name": name, "content": text}}}}
            turns += [
                {{"from": "gpt", "value": "<tool_call>" + json.dumps(call) + "</tool_call>"}},
                {{"from": "tool", "value": "<tool_response>" + json.dumps(result) + "</tool_response>"}},
            ]
            routes = dict(line[2:].split(": ", 1) for line in text.splitlines() if line.startswith("- "))
            states = prompt.split("in this order: ")[1].split(".")[0].split(", ")
            answer = [routes[state] for state in states]
        turns.append({{"from": "gpt", "value": json.dumps(answer)}})
        return {{"messages": turns, "completed": True, "api_calls": 1}}
    def _convert_to_trajectory_format(self, messages, *args): return messages
    def close(self): pass
""")


def invoke(tmp_path, monkeypatch, *, read_skill):
    fake_checkout(tmp_path, read_skill=read_skill)
    monkeypatch.setenv("PILOT_TEST_KEY", "pilot-test-key")
    monkeypatch.setenv("PILOT_UNUSED_SECRET", "must-not-reach-child")
    result = subprocess.run([
        sys.executable, "-m", "hermes_improve.skill_pilot",
        "--hermes-agent-dir", str(tmp_path), "--model", "test",
        "--api-key-env", "PILOT_TEST_KEY", "--pairs", "2",
    ], capture_output=True, text=True, timeout=30, check=True)
    assert "pilot-test-key" not in result.stdout
    return json.loads(result.stdout)


def test_cli_measures_autonomous_use_and_improvement(tmp_path, monkeypatch):
    report = invoke(tmp_path, monkeypatch, read_skill=True)
    assert report["status"] == "completed"
    assert report["diagnostic_only"] is True
    assert report["control"]["content_received"] is True
    assert report["summary"] == {
        "valid_pairs": 2, "gains": 2, "losses": 0, "candidate_content_received": 2,
    }
    assert SKILL not in prompt_for(("opened", "sealed"))


def test_cli_separates_discovery_failure_from_broken_positive_control(tmp_path, monkeypatch):
    report = invoke(tmp_path, monkeypatch, read_skill=False)
    assert report["control"]["correct"] is True
    assert report["pairs"][0]["candidate"]["requested"] is False
    assert report["summary"] == {
        "valid_pairs": 2, "gains": 0, "losses": 0, "candidate_content_received": 0,
    }


def test_requested_skill_is_not_evidence_of_delivery():
    call = {"name": "skill_view", "arguments": {"name": SKILL}}
    result = measure({
        "completed": True, "api_calls": 2, "conversations": [
            {"from": "gpt", "value": "<tool_call>" + json.dumps(call) + "</tool_call>"},
            {"from": "tool", "value": '<tool_response>{"name":"skill_view","content":{"error":"not found"}}</tool_response>'},
            {"from": "gpt", "value": "[]"},
        ],
    }, ["M7R", "J4X"], "nonce")
    assert result.requested is True
    assert result.content_received is False
    assert result.correct is False


def test_timeout_or_broken_control_does_not_run_scored_arms(monkeypatch):
    from hermes_improve import skill_pilot

    calls = []

    def fail(_args, _case, arm, _key):
        calls.append(arm)
        return skill_pilot.Result("timeout")

    monkeypatch.setattr(skill_pilot, "run_case", fail)
    report = skill_pilot.evaluate(type("Args", (), {"model": "test", "pairs": 3}), "dummy")
    assert calls == ["control"]
    assert report["status"] == "positive_control_failed"
    assert not report["pairs"]
