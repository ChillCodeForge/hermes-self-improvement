"""Grade saved Hermes batch sessions from operator-supplied result snapshots.

No model calls, session execution, or database writes. Supply a JSON manifest
with schema_version 1 and checks [{session_id, artifact, expected_text}].
Snapshots are rooted at EVIDENCE_DIR/<session_id>/<artifact>. The operator
must obtain them independently and keep them stable while running this tool.
Use --labels-only to emit JSONL for the existing sessions import-labels CLI.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .batch_ingestion import load_batch_runner_export
from .deliverables import MAX_DELIVERABLE_BYTES, collect_deliverables
from .sandbox import validate_relative_path

_MAX_MANIFEST_BYTES = 2 * 1024 * 1024
_MAX_CHECKS = 10_000
_SESSION_ID = re.compile(r"hermes-batch-[0-9a-f]{64}")


@dataclass(frozen=True)
class Check:
    artifact: PurePosixPath
    expected_sha256: str


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("manifest contains duplicate keys")
        result[key] = value
    return result


def load_checks(path: Path) -> dict[str, Check]:
    with path.open("rb") as stream:
        raw = stream.read(_MAX_MANIFEST_BYTES + 1)
    if len(raw) > _MAX_MANIFEST_BYTES:
        raise ValueError("manifest exceeds the 2 MiB limit")
    try:
        manifest = json.loads(raw, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        raise ValueError("manifest must be valid JSON without duplicate keys") from None
    if (not isinstance(manifest, dict) or set(manifest) != {"schema_version", "checks"}
            or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1):
        raise ValueError("manifest must contain schema_version 1 and checks")
    rows = manifest["checks"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= _MAX_CHECKS:
        raise ValueError("manifest must contain 1 to 10,000 checks")
    checks = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"session_id", "artifact", "expected_text"}:
            raise ValueError("each check must contain only session_id, artifact and expected_text")
        key = row["session_id"]
        if not isinstance(key, str) or not _SESSION_ID.fullmatch(key) or key in checks:
            raise ValueError("each check must use a unique Hermes batch session ID")
        try:
            artifact = validate_relative_path(row["artifact"], label="artifact", allow_root=False)
        except ValueError:
            raise ValueError("artifact must be a safe workspace-relative path") from None
        if artifact.as_posix() != row["artifact"] or any(len(part) > 255 for part in artifact.parts):
            raise ValueError("artifact must be a normalized workspace-relative path")
        expected = row["expected_text"]
        if not isinstance(expected, str):
            raise ValueError("expected_text must be a UTF-8 string")
        expected = expected.encode("utf-8")
        if len(expected) > MAX_DELIVERABLE_BYTES:
            raise ValueError("expected_text exceeds the artifact size limit")
        checks[key] = Check(artifact, hashlib.sha256(expected).hexdigest())
    return checks


def verify(exports: list[dict], checks: dict[str, Check], snapshots: Path) -> dict:
    if set(checks) - {row["session_id"] for row in exports}:
        raise ValueError("manifest refers to a session that is not in this batch")
    rows = []
    counts: Counter[str] = Counter()
    for row in exports:
        key = row["session_id"]
        check = checks.get(key)
        outcome = "unknown"
        if row["final_status"] != "completed":
            reason = "incomplete_session"
        elif not check:
            reason = "no_rule"
        else:
            directory = snapshots / key
            try:
                # The collector rejects escaping the workspace. Also disallow
                # symlinked snapshot roots and intermediate path components.
                path = directory
                symbolic = path.is_symlink()
                for part in check.artifact.parts:
                    path /= part
                    symbolic = symbolic or path.is_symlink()
                if symbolic:
                    reason = "not_a_file"
                else:
                    [artifact] = collect_deliverables((check.artifact.as_posix(),), directory)
                    if artifact["status"] == "ok":
                        outcome = "correct" if artifact["sha256"] == check.expected_sha256 else "incorrect"
                        reason = "exact_artifact_match" if outcome == "correct" else "artifact_mismatch"
                    else:
                        reason = artifact["status"]
            except (OSError, RuntimeError):
                reason = "artifact_unreadable"
        counts[outcome] += 1
        rows.append({"session_id": key, "outcome": outcome, "reason": reason})
    return {"counts": {name: counts[name] for name in ("correct", "incorrect", "unknown")}, "results": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--labels-only", action="store_true", help=(
        "output import-ready JSONL; unknown outcomes are omitted. Inspect before importing."
    ))
    args = parser.parse_args(argv)
    if not args.evidence_dir.is_dir() or args.evidence_dir.is_symlink():
        parser.error("--evidence-dir must be a directory, not a symlink")
    try:
        checks = load_checks(args.manifest)
        exports = load_batch_runner_export(args.trajectories)
        report = verify(exports, checks, args.evidence_dir.resolve(strict=True))
    except OSError:
        parser.error("could not read input files")
    except (ValueError, RecursionError):
        # Input content (including third-party parser errors) may be sensitive.
        parser.error("invalid input manifest or batch; check argument formats and session IDs")
    if args.labels_only:
        for row in report["results"]:
            if row["outcome"] != "unknown":
                print(json.dumps({
                    "session_id": row["session_id"], "outcome": row["outcome"],
                    "source": "verifier", "note": row["reason"],
                }))
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
