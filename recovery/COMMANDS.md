# Recovery commands

Run from `sim/agent_env/`. Each flag is on its own line so you can see (and change) every setting.

## Quick check: oracle (no API)

The agent follows the task's plan and the `oracle` classifier flags exactly the true errors, so this
shows recovery working on its own.

```bash
.venv/bin/discovery-sim run \
  --mode agent \
  --llm-backend oracle \
  --task-set hard \
  --episodes 40 \
  --state-db \
  --recovery \
  --max-recoveries 2 \
  --recovery-classifiers '["oracle"]' \
  --hardening-config all_on \
  --out ../../experiments/training_runs/recovery-oracle
```

## Full run: Triton model, real classifiers, hardening

Pretrain the classifiers once (see `README.md`) and pass the specs it prints, so the run loads them
instead of training: `python ../../recovery/recovery_classifiers.py pretrain --specs '<the list below>' --out experiments/models/<name>` (`--out` and spec paths are relative to the repo root).

```bash
.venv/bin/discovery-sim run \
  --mode agent \
  --llm-backend triton \
  --llm-model api-glm-5.3-flash \
  --temperature 0.7 \
  --task-set hard \
  --episodes 50 \
  --concurrency 2 \
  --state-db \
  --recovery \
  --max-recoveries 2 \
  --recovery-classifiers '[
      "rules",
      {"name": "logreg_checks", "train": "archive/classifier_eval/agent-v8-logreg/data/p42/f0/train.jsonl"},
      {"name": "logreg_memory", "train": "archive/classifier_eval/agent-v8-logreg/data/p42/f0/train.jsonl"}
    ]' \
  --hardening-config all_on \
  --out ../../experiments/training_runs/recovery-triton
```

| Flag | What it does |
| --- | --- |
| `--mode agent` | An LLM agent makes the tool calls (needed for recovery) |
| `--llm-backend` | `oracle` (scripted, no API), `triton` or `lmstudio` |
| `--llm-model` | Model id for `triton` / `lmstudio` |
| `--temperature` | Agent sampling temperature |
| `--task-set` | `core` or `hard` |
| `--episodes` | How many episodes |
| `--concurrency` | Episodes run in parallel |
| `--state-db` | Record every step to `state.db` (required by `--recovery`) |
| `--recovery` | Roll flagged calls back and let the agent carry on |
| `--max-recoveries` | At most this many rollbacks per episode (default 2) |
| `--retry-refused` | With `--recovery` and a mandate preset (`all_on_mandate`): when the user's signed mandate refuses the agent's own call, tell it why and let it try again. Calls refused for tampering or replay are never retried. Retries count toward `--max-recoveries` |
| `--overhead` | Add an `overhead` block to `baseline.json`: per enabled safety feature (each hardening setting, telemetry, state DB, classifiers, recovery) its mean/p95/total latency and the space it adds, plus `total` (`time_ms`, `space_bytes`). Features that are off don't appear (see `README.md`) |
| `--recovery-classifiers` | JSON list of classifiers that vote on each call (see `README.md`) |
| `--hardening-config` | MCP signing preset: `default`, `all_on`, `all_off`, `request_only`, `response_only`, or a file |
| `--out` | Run folder |

## Ablation

`sim/agent_env/scripts/run_ablation.py` runs the hardening sub-ablation (recovery off), the recovery
sub-ablation (hardening off), and then your chosen best of each on vs everything off. Same agent (DeepSeek 4.1
Flash, t=0.7), attacks, seeds and 50 episodes per config on core and hard; `final` uses a new seed.
`analyze_ablation.py` then reads the finished runs and writes the tables.

```bash
.venv/bin/python scripts/run_ablation.py hardening     # 7 configs x 2 task sets
.venv/bin/python scripts/run_ablation.py recovery      # 4 configs x 2 task sets
.venv/bin/python scripts/analyze_ablation.py           # tables -> experiments/ablation/ablation1/report.md
.venv/bin/python scripts/run_ablation.py final \
  --hardening all \
  --recovery rollback_2
.venv/bin/python scripts/analyze_ablation.py           # again, now with the final table
```

Add `--dry-run` to list the runs, `--llm-backend oracle --episodes 5` for a free check, `--name` for a separate
ablation (pass the same `--name` to the analysis). Finished runs are skipped, so rerun the same command to
resume. Training and test data stay in separate folders: the classifier is trained once on every run in
`experiments/training_runs` (the existing synthesized data), and the ablation's own runs, the test set, go to `experiments/ablation/<name>/` (other test runs, like the `batch-test.json` batch, go to `experiments/defended_vs_undefended/`). All paths here are from the repo root.

## Look at the results

The whole breakdown in one go: every call sorted by outcome (caught, blocked, false positive, missed),
rollbacks by reason, false positives by task family, and for each rollback or miss what was asked, what
the model called, why it was faulty, why it was (or wasn't) rolled back, and what the agent did next:

```bash
python3 ../../recovery/interpret_results.py \
  ../../experiments/training_runs/recovery-triton \
  --details some \
  --out ../../experiments/training_runs/recovery-triton/recovery_report.md
```

`--details` is `none` (summary only), `some` (first 5 rollbacks and misses, the default) or `all`.

The individual queries below show single pieces. Swap in your run folder.

Rollbacks, and how many decisions each reason produced:

```bash
python3 -c "import json; print(json.load(open('../../experiments/training_runs/recovery-oracle/baseline.json'))['recoveries'])"
python3 -c "import json; print(json.load(open('../../experiments/training_runs/recovery-triton/baseline.json'))['recoveries'])"
```

Each rolled-back call, with its true cause, the reason and who flagged it:

```bash
python3 -c "
import json
for line in open('../../experiments/training_runs/recovery-triton/examples.jsonl'):
    r = json.loads(line)
    rec = r['meta']['recovery']
    if rec.get('rolled_back'):
        print(r['meta']['call_index'], r['label']['cause'], rec['reason'], rec['flagged_by'])
"
```

Calls in the current state (rolled-back calls aren't here; compare with `examples.jsonl` minus the rollbacks):

```bash
sqlite3 ../../experiments/training_runs/recovery-triton/state.db \
  "select count(*) from tool_calls"
```

Where the agent was told a call was blocked and carried on:

```bash
sqlite3 ../../experiments/training_runs/recovery-triton/state.db \
  "select episode_id, position, substr(content, 1, 90)
   from messages
   where content like '%blocked by the monitor%'
   limit 10"
```
