# Skill discovery pilot (F30)

Use a known-good synthetic skill to separate three questions:

1. Did Hermes request the skill through `skill_view`?
2. Did Hermes actually receive its contents? A per-run receipt embedded in
   the skill must appear in the tool's response, not in an agent's claim.
3. Does the skill improve the deterministically checked task result?

The control first names the skill explicitly. If it cannot retrieve the skill
**and** answer correctly, the command exits nonzero and skips A/B; inspect the
Hermes checkout, tool-calling endpoint or trace format before concluding that
discovery fails. The paired arms use **identical prompts without the skill's
name**: baseline has no pilot skill, candidate has it. Each case uses a fresh
Hermes home; execution order alternates by pair. Only synthetic task data is
sent. This is a deliberately small, one-shot diagnostic, not a representative
benchmark, a lab rerun with identical settings, or signed promotion evidence.
It cannot approve, deploy or change anything in a production Hermes profile.

## Run it

Use a trusted, clean checkout of Hermes (no project `.env`) with its own
installed dependencies. Start a tool-calling OpenAI-compatible endpoint first.
From this repository with `pip install -e .`:

```bash
python -m hermes_improve.skill_pilot \
  --hermes-agent-dir /path/to/clean/hermes-agent \
  --hermes-python /path/to/hermes-venv/bin/python \
  --base-url http://127.0.0.1:11434/v1 \
  --model qwen3:8b --pairs 3
```

If you want a model comparison, first use the same command with `--model
qwen3:4b`. Keep the checkout and all other arguments fixed. The model
endpoint must support native function calling; an HTTP 200 without tool
calls is not a successful control. No credentials are needed on a local
unauthenticated endpoint. Remote HTTPS requires an explicitly selected
`--api-key-env VAR`; requests may incur usage on that endpoint. The key is
not written to the report or passed on the command line. The pilot offers
the skills toolset, not shell, network or file tools; Hermes v0.22.2 also
prunes skill editing in one-shot mode. Run under the same test isolation you
use for any trusted research checkout.

## Read the result

- **Control fails:** no scored pairs; a setup failure isn't a zero delta.
- **No spontaneous receipt with a working control:** skill discovery is the
  bottleneck on these tasks, not necessarily candidate content.
- **Receipt without a gain:** the skill was available but didn't improve
  the checked outcome. Review the content or task before testing more.
- **Receipt with consistent paired gains:** repeat on a few unhinted,
  real tasks through the existing SMOKE evaluator before expanding scope.

`valid_pairs` excludes incomplete pairs. Inspect the per-pair results and
any losses; counts from this tiny diagnostic are not statistical evidence.
