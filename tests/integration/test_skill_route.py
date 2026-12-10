import json
import os
import subprocess
import sys


def test_preview_and_real_launcher_arguments_without_a_model(tmp_path):
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps({"version": 1, "routes": [
        {"skill": "data-aggregation", "requires": ["sum", "paid orders"]},
        {"skill": "finance-reports", "requires": ["sum", "monthly report"]},
    ]}))
    fake = tmp_path / "hermes"
    fake.write_text("#!/usr/bin/env python3\nimport json,sys\n"
                    "print(json.dumps({'argv':sys.argv[1:], 'query':sys.stdin.read()}))\n")
    fake.chmod(0o755)
    cmd = [sys.executable, "-m", "hermes_improve.skill_route", "--rules", str(rules), "--hermes-bin", str(fake)]

    def run(query, *flags):
        result = subprocess.run(cmd + list(flags), input=query, text=True,
                                capture_output=True, check=True, timeout=10, env=os.environ)
        return json.loads(result.stdout)

    query = "Sum the paid orders. `echo nothing`"
    assert run(query) == {"skill": "data-aggregation", "reason": "matched", "ran_hermes": False}
    launched = run(query, "--run")
    expected = ["chat", "--oneshot", "--query-file", "-"]
    assert launched == {"argv": expected + ["--skills", "data-aggregation"], "query": query}
    ambiguous = "Sum paid orders for the monthly report"
    assert run(ambiguous)["reason"] == "ambiguous"
    assert run(ambiguous, "--run")["argv"] == expected
    assert run("Summarize paid orders")["reason"] == "no_match"


def test_rejects_unsafe_skill_and_duplicate_fields(tmp_path):
    rules = tmp_path / "rules.json"
    cmd = [sys.executable, "-m", "hermes_improve.skill_route", "--rules", str(rules)]
    for data in (
        '{"version":1,"routes":[{"skill":"../outside","requires":["sum","orders"]}]}',
        '{"version":1,"version":1,"routes":[]}',
    ):
        rules.write_text(data)
        result = subprocess.run(cmd, input="Sum orders", text=True, capture_output=True, timeout=10)
        assert result.returncode == 2
        assert not result.stdout
