"""Offline regression: a successful read does not prove a correct sum."""
import csv
import io
import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from hermes_improve.batch_ingestion import load_batch_runner_export
from hermes_improve.ingestion import SessionQueue
from hermes_improve.session_verify import load_checks, verify


CSV_INPUT = "status,amount\npaid,12.25\npending,500.00\npaid,3.75\n"
EXPECTED = f"{sum(Decimal(row['amount']) for row in csv.DictReader(io.StringIO(CSV_INPUT)) if row['status'] == 'paid'):.2f}\n"
LAB = Path(__file__).parents[1] / "fixtures" / "hermes" / "s6_lab_trajectories.jsonl"


def inputs(tmp_path):
    batch = tmp_path / "trajectories.jsonl"
    traces = []
    for index in range(5):
        traces.append({
            "prompt_index": index,
            "completed": index != 3,
            "partial": index == 3,
            "conversations": [
                {"from": "human", "value": "Sum the paid orders and write revenue.txt"},
                {"from": "tool", "value": "<tool_response>" + json.dumps({
                    "name": "read_file", "content": {"success": True, "content": CSV_INPUT},
                }) + "</tool_response>"},
                {"from": "gpt", "value": "I successfully verified the total and wrote the file."},
            ],
            "tool_stats": {"read_file": {"count": 1, "success": 1, "failure": 0}},
            # This claim is untrusted and must be ignored.
            "outcome": "correct",
        })
    batch.write_text("\n".join(map(json.dumps, traces)) + "\n")
    exports = load_batch_runner_export(batch)
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    manifest = tmp_path / "manifest.json"
    rules = []
    for index, row in enumerate(exports):
        key = row["session_id"]
        workspace = snapshots / key
        workspace.mkdir()
        if index != 4:
            rules.append({"session_id": key, "artifact": "revenue.txt", "expected_text": EXPECTED})
        if index in {0, 1, 3}:
            (workspace / "revenue.txt").write_text("12.25\n" if index == 0 else EXPECTED)
    manifest.write_text(json.dumps({"schema_version": 1, "checks": rules}))
    return batch, exports, snapshots, manifest


def run(module, *args, home):
    command = [sys.executable, "-m", module, *(str(x) for x in args)]
    return subprocess.run(command, env={**os.environ, "HERMES_IMPROVE_HOME": str(home)},
                          capture_output=True, text=True, timeout=15, check=True).stdout


def test_cli_grades_wrong_total_and_round_trips_into_dreaming_queue(tmp_path):
    batch, exports, snapshots, manifest = inputs(tmp_path)
    home = tmp_path / "state"
    args = (batch, "--evidence-dir", snapshots, "--manifest", manifest)
    report = json.loads(run("hermes_improve.session_verify", *args, home=home))
    assert not home.exists(), "preview must not create production state"
    assert report["counts"] == {"correct": 1, "incorrect": 1, "unknown": 3}
    assert [row["reason"] for row in report["results"]] == [
        "artifact_mismatch", "exact_artifact_match", "missing", "incomplete_session", "no_rule",
    ]
    assert "500.00" not in json.dumps(report)
    labels = tmp_path / "verified.jsonl"
    labels.write_text(run("hermes_improve.session_verify", *args, "--labels-only", home=home))
    run("hermes_improve.cli", "ingest-batch", batch, home=home)
    result = json.loads(run("hermes_improve.cli", "sessions", "import-labels", labels, home=home))
    assert result == {"labelled": 2}
    queue = SessionQueue(home / "sessions.sqlite3")
    assert [queue.get(row["session_id"]).get("outcome", {}).get("label") for row in exports] == [
        "incorrect", "correct", None, None, None,
    ]


def test_old_trace_without_artifact_is_unknown(tmp_path):
    exports = load_batch_runner_export(LAB)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "checks": [{
        "session_id": exports[0]["session_id"], "artifact": "info.txt", "expected_text": "VERIFIER-ONLY",
    }]}))
    report = verify(exports, load_checks(manifest), tmp_path)
    assert report["results"][0]["reason"] == "missing"
    assert report["counts"] == {"correct": 0, "incorrect": 0, "unknown": len(exports)}


def test_symlinked_artifact_is_unknown(tmp_path):
    _, exports, snapshots, manifest = inputs(tmp_path)
    artifact = snapshots / exports[0]["session_id"] / "revenue.txt"
    artifact.unlink()
    outside = tmp_path / "outside.txt"
    outside.write_text(EXPECTED)
    artifact.symlink_to(outside)
    report = verify(exports, load_checks(manifest), snapshots)
    assert report["results"][0]["reason"] == "not_a_file"
    assert report["counts"]["correct"] == 1


@pytest.mark.parametrize("artifact", ["../revenue.txt", "/etc/passwd", "a//b"])
def test_manifest_cannot_escape_or_alias_workspace_path(tmp_path, artifact):
    _, _, _, manifest = inputs(tmp_path)
    body = json.loads(manifest.read_text())
    body["checks"][0]["artifact"] = artifact
    manifest.write_text(json.dumps(body))
    with pytest.raises(ValueError):
        load_checks(manifest)
