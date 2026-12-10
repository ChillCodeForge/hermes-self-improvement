import io
import json
import subprocess
import sys
from pathlib import Path

from hermes_improve import skill_audit


def tagged(tag, value):
    return f"<{tag}>\n{json.dumps(value)}\n</{tag}>"


def trajectory(*, reply=None, partial=False, request=True, role="tool"):
    conversations = [{"from": "human", "value": "PRIVATE-TEST-PROMPT"}]
    if request:
        conversations.append({"from": "gpt", "value": tagged(
            "tool_call", {"name": "skill_view", "arguments": {"name": "returns"}}
        )})
    if reply is not None:
        conversations.append({"from": role, "value": tagged(
            "tool_response", {"name": "skill_view", "content": reply}
        )})
    if not partial:
        conversations.append({"from": "gpt", "value": "done"})
    return {"conversations": conversations, "completed": not partial, "partial": partial, "api_calls": 1}


def success(name="returns"):
    return {"success": True, "name": name, "content": "PRIVATE-SKILL-TEXT </tool_response>"}


def test_cli_counts_receipts_without_printing_private_data(tmp_path):
    source = tmp_path / "private-path.jsonl"
    rows = [
        trajectory(reply=success()),
        trajectory(reply={"success": False, "name": "returns", "error": "missing"}),
        trajectory(reply=success("unrelated")),
        trajectory(reply=success(), role="gpt"),
        trajectory(reply=success(), request=False),
        trajectory(partial=True, request=False),
        trajectory(partial=True, request=True),
        trajectory(partial=True, reply=success()),
    ]
    source.write_text("\n".join(map(json.dumps, rows)) + "\n{broken\n")
    result = subprocess.run(
        [sys.executable, "-m", "hermes_improve.skill_audit", "--skill", "returns", str(source)],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 1
    assert "PRIVATE" not in result.stdout + result.stderr and source.name not in result.stdout + result.stderr
    assert json.loads(result.stdout) == {"diagnostic_only": True, "files_in_input_order": [{
        "confirmed": 2, "requested_unconfirmed": 4, "no_request": 1, "unobserved": 1, "malformed": 1,
        "input_limit_reached": False,
    }]}


def test_oversized_row_is_discarded_without_losing_following_row(monkeypatch):
    monkeypatch.setattr(skill_audit, "MAX_ROW_BYTES", 512)
    following = json.dumps(trajectory(request=False)).encode()
    report = skill_audit.audit(io.BytesIO(b"x" * 2048 + b"\n" + following), frozenset({"returns"}))
    assert report["malformed"] == 1
    assert report["no_request"] == 1
    assert report["input_limit_reached"] is False


def test_activity_is_bounded_even_while_discarding_an_oversized_row(monkeypatch):
    monkeypatch.setattr(skill_audit, "MAX_ROW_BYTES", 8)
    monkeypatch.setattr(skill_audit, "MAX_INPUT_BYTES", 20)
    report = skill_audit.audit(io.BytesIO(b"x" * 8192), frozenset({"returns"}))
    assert report["malformed"] == 1
    assert report["input_limit_reached"] is True


def test_repo_lab_fixture_can_be_audited_offline():
    file = Path(__file__).parents[1] / "fixtures" / "hermes" / "s6_lab_trajectories.jsonl"
    with file.open("rb") as stream:
        report = skill_audit.audit(stream, frozenset({"returns"}))
    assert report["malformed"] == 0
    assert report["confirmed"] == 0
    assert report["no_request"] > 0


def test_detached_tool_receipt_is_not_attributed_to_an_earlier_request():
    record = trajectory(reply=success())
    record["conversations"].insert(2, {"from": "gpt", "value": "Unrelated turn."})
    assert skill_audit.classify(record, frozenset({"returns"})) == "requested_unconfirmed"


def test_parallel_receipt_must_belong_to_the_target_call():
    targets = frozenset({"returns", "shop/returns"})

    def classify(*, with_ids, response_id):
        record = trajectory()
        requests = [
            {"name": "skill_view", "arguments": {"name": "shop/returns"}},
            {"name": "skill_view", "arguments": {"name": "other/returns"}},
        ]
        if with_ids:
            for request, call_id in zip(requests, ("target", "other")):
                request["id"] = call_id
        record["conversations"][1]["value"] = "\n".join(tagged("tool_call", call) for call in requests)
        record["conversations"].insert(2, {"from": "tool", "value": tagged(
            "tool_response", {"tool_call_id": response_id, "name": "skill_view", "content": success()}
        )})
        return skill_audit.classify(record, targets)

    assert classify(with_ids=False, response_id="other") == "requested_unconfirmed"
    assert classify(with_ids=True, response_id="other") == "requested_unconfirmed"
    assert classify(with_ids=True, response_id="target") == "confirmed"


def test_linked_file_does_not_confirm_skill_instructions():
    record = trajectory(reply=success())
    record["conversations"][1]["value"] = tagged("tool_call", {
        "name": "skill_view", "arguments": {"name": "returns", "file_path": "references/example.md"},
    })
    assert skill_audit.classify(record, frozenset({"returns"})) == "requested_unconfirmed"
