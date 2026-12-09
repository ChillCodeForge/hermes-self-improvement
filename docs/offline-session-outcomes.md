# Verify archived Hermes session outcomes offline

A completed conversation or a successful tool call is not a correct result.
Use `hermes_improve.session_verify` to compare a captured output file against
a known result. The verifier does not execute the session, call a model,
trust claims in a transcript, or write to the session queue.

1. Keep the saved Hermes batch `trajectories.jsonl`. Use the session IDs
   returned by `hermes-improve ingest-batch trajectories.jsonl` to bind each
   check to the exact run. The IDs are derived from the batch records.
2. Save an operator-controlled snapshot of the result at
   `EVIDENCE_DIR/<session_id>/<artifact>`. Obtain it from that run, independently
   of its chat answer. The agent must not be able to change the snapshot or
   the verification manifest during grading.
3. Create a JSON manifest with a `schema_version` of 1 and a `checks` array.
   Each entry holds `session_id`, a workspace-relative `artifact` such as
   `revenue.txt`, and the authoritative `expected_text`, including newlines.
4. Preview the outcome before importing labels:

```bash
python -m hermes_improve.session_verify trajectories.jsonl \
  --manifest expected.json --evidence-dir snapshots

python -m hermes_improve.session_verify trajectories.jsonl \
  --manifest expected.json --evidence-dir snapshots --labels-only > verified.jsonl
hermes-improve sessions import-labels verified.jsonl
```

The existing import intentionally replaces an earlier label for the same
session. Review the export before applying it, especially if there are
manual labels. Empty exports need not be imported.

Exact matches are **correct**; verified file contents that differ are
**incorrect**. Incomplete sessions, missing checks, missing snapshots, or
unreadable artifacts are **unknown** and never exported as verifier labels.
The report lists IDs and reasons, not prompts or artifact contents.
A verified artifact is evidence for the declared output only, not for whether
any other part of the task was done correctly. The verifier does not promote
candidates or replace benchmark verification.
