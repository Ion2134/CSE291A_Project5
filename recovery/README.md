# Recovery

Everything about undoing bad tool calls while an agent runs, in two modules:

| Module | What it does |
| --- | --- |
| `recovery_classifiers.py` | The banking monitors as plug-in **classifiers** the simulator asks about every tool call, plus the majority vote (`decide`) |
| `recovery.py` | The **rules** for when a call is rolled back (`RecoveryPolicy`), and the **rollback** of the recorded state (`rollback`) |
| `interpret_results.py` | Breaks a recovery run down: outcomes, false positives, why each rollback happened ([commands](COMMANDS.md)) |
| `FINDINGS.md` | Known classifier and recovery issues seen in runs, for reports |

Two packages it relies on live inside this folder: [`state_db/`](state_db/README.md) (the recorded
state a rollback restores) and [`mcp_hardening/`](mcp_hardening/README.md) (request/response signing
and telemetry).

`sim/agent_env` uses them with `--recovery-classifiers` (score and vote) and `--recovery` (act on it).
`recovery.py` uses only the standard library; `recovery_classifiers.py` needs [`mlp_baseline`](../classifiers/mlp_baseline/) and finds
`classifiers/logreg_baseline/` and `classifiers/knn_baseline/` from the repo checkout.

## Setup

```bash
python3.12 -m venv recovery/.venv      # an arm64 Python: torch has no Intel-Mac builds past 2.2
recovery/.venv/bin/pip install -e classifiers/mlp_baseline -e recovery/state_db -e "recovery[dev]"
sim/agent_env/.venv/bin/pip install -e classifiers/mlp_baseline -e recovery     # so the simulator can import it
```

Tests: `cd recovery && .venv/bin/python -m pytest -q`.

## The classifiers (`recovery_classifiers.py`)

Every classifier has the same two methods (dependency injection: the simulator only knows this shape):

```python
fit(train_rows) -> self           # no-op for the ones that need no training
predict(rows)   -> (n, 3) array    # cause probabilities: none, agent, adversary
```

Rows are the monitor format used everywhere else (`{"state", "expected", "questions"}`, as in
`laya_train.jsonl`). All classifiers except `oracle` see the **middleware view** (no `ledger_snapshot`,
no `received_args`) unless their spec sets `"view": "full"`.

| Name | Needs | Wraps |
| --- | --- | --- |
| `oracle` | nothing | the true label (a perfect classifier: the recovery upper bound) |
| `rules` | nothing | `mlp_baseline.checks.rule_cause` |
| `rules_plus` | `train` | `mlp_baseline.variants.rule_cause_plus` |
| `logreg_checks`, `logreg_memory` | `train` | `classifiers/logreg_baseline/logreg.py` (`fit_logreg`) |
| `knn`, `knn_embed` | `train` | `classifiers/knn_baseline/knn.py` (`fit_knn`); `knn_embed` also needs `transformers` |
| `mlp`, `mlp_embed`, `stacking` | `checkpoint` | a model folder saved by `mlp-baseline` (`load_mlp`, `load_stacker`) |

`laya` isn't wrapped yet (it needs its own environment). To add a classifier, write a class with
`fit`/`predict` in `recovery_classifiers.py` and add it to `CLASSIFIERS`.

### Specs

A run lists them with `--recovery-classifiers` (or `"recovery_classifiers"` in a batch config) as a
JSON list. Each entry is a name, or a dict with the name and its inputs:
- Paths are relative to the repo root.
- Other keys are passed to the classifier, e.g. `"injection_detector": "char_ngram"` for logreg, or
  `"neighbors": 7` for kNN.
- `"label"` lets one classifier appear twice under different names.

```json
[
  "oracle",
  "rules",
  {"name": "logreg_checks", "train": "archive/classifier_eval/agent-v8-logreg/data/p42/f0/train.jsonl"},
  {"name": "logreg_checks", "label": "logreg_ngram", "train": "archive/classifier_eval/agent-v8-logreg/data/p42/f0/train.jsonl",
   "injection_detector": "char_ngram"}
]
```

Classifiers are built and fitted once per run, before the first episode.

### Pretrained classifiers

Training isn't part of a run's cost, so train once and load the result. `pretrain` fits every spec that
needs training, saves each one to `<out>/<label>.pkl` (with its training file's SHA-256 and library
versions), and prints the specs to run with:

```bash
recovery/.venv/bin/python recovery/recovery_classifiers.py pretrain \
  --specs '["rules", {"name": "logreg_checks", "train": "archive/classifier_eval/agent-v8-logreg/data/p42/f0/train.jsonl"}]' \
  --out experiments/models/agent-v8-p42-f0
# -> ["rules", {"name": "logreg_checks", "pretrained": "experiments/models/agent-v8-p42-f0/logreg_checks.pkl"}]
```

A `"pretrained"` spec reads no training rows and fits nothing, and its predictions are identical to the
freshly trained model's. Load the files with the same scikit-learn version that saved them.

### The vote

A classifier **flags** a call when its most likely cause is `agent` or `adversary`. The vote says
"recover" when **more than half** of the classifiers flag the call (`decide`). With an empty list,
no classifiers are called.

Classifiers aren't asked about calls [MCP hardening](mcp_hardening/README.md) already rejected.
Those are an error with empty output, which they never trained on, so `classifier_outputs` is `null`
for them.

## When a call is rolled back (`recovery.py`)

`RecoveryPolicy.decide(hardening_failure_stage, classifier_vote, mandate_verified, single_use, own_call_refused, retry_refused)` applies these rules in order:

| Situation | Rolled back? | `reason` |
| --- | --- | --- |
| The user's signed mandate refused the agent's **own** call (`mandate_violation` with a valid request signature, so nothing changed it on the way), and `--retry-refused` is on | no: nothing ran. The agent gets the refusal reason and may correct the call; this counts toward the cap | `retry_allowed` |
| Hardening rejected the call **before** the tool ran (`bad_request_sig`, replay, stale timestamp, or a signed-mandate refusal such as `mandate_violation`) | no: nothing changed | `blocked_before_tool` |
| The response failed its check, but the call passed a **single-use** signed mandate (hardening `mandate_binding.single_use`) | no: it is what the user signed for and can't be repeated; the agent gets `VERIFIED_REPLY` instead of the untrusted output | `verified_reply_withheld` |
| Hardening rejected the **response** after the tool ran (`bad_response_sig`) | yes: the tool's effect is undone | `response_sig_failed` |
| The call passed the user's signed mandate (hardening `mandate_binding`) | no: a hard rule outranks the classifiers, which aren't asked about it | `mandate_verified` |
| The classifiers' vote says recover | yes | `classifiers` |
| It doesn't | no | `not_flagged` |
| No classifiers configured | no | `no_classifiers` |

There's one policy per episode, with a cap: after `max_recoveries` rollbacks (default 2), a call that
would be rolled back isn't (`cap_reached`). This stops an agent that keeps repeating a bad call from
looping forever.

Without `--recovery`, the vote is only recorded and nothing is rolled back.

## What a rollback does

`rollback(store, episode_id, to_seq)` calls the state store's `delete_after(episode_id, to_seq)` and
returns the ledger and conversation as of `to_seq`. In `agent_env`:

1. `to_seq` is the step right before the flagged call ran: the assistant message that made it.
2. The ledger is restored in place from that snapshot, which undoes the transfer or side effect.
3. The call is removed from the agent's context, so later calls' state doesn't show it.
4. The agent gets `BLOCKED_REPLY` (`{"error": "blocked by the monitor; state restored to before this call"}`)
   instead of the output, and carries on within its step budget.

## Where it shows up

| Where | What |
| --- | --- |
| `examples.jsonl` → `meta.classifier_outputs` | `{label: {none, agent, adversary}}` for that call |
| `examples.jsonl` → `meta.recovery` | the vote `{recover, flagged_by}`; with `--recovery` also `reason`, `rolled_back`, `to_seq`. Rolled-back calls stay here (they're real training data). |
| `state.db` → `tool_calls` | `classifier_outputs`, `recover`, `call_id`; rolled-back calls are deleted (it holds the current state) |
| telemetry | the span is kept (it's the history), with `discovery_sim.recovery.rolled_back` and `.reason` |
| `baseline.json` → `recoveries` | rollbacks in total, and decisions counted by reason (with `--recovery`) |
| `run_manifest.json` | `recovery_classifiers` (the specs), `recovery`, `max_recoveries` (and `overhead` with `--overhead`) |
| `baseline.json` → `overhead` | with `--overhead`: time and space per enabled feature, and the total ([below](#run-overhead---overhead)) |
| `task_correct` | judged on the calls that stand: rolled-back calls' labels don't count, and the final ledger must satisfy the task |

To join a DB row to its telemetry span, use `(episode_id, call_id)`; `call_id` is the span's `gen_ai.tool.call.id`.

## Run overhead (`--overhead`)

`--overhead` (or `"overhead": true` in a batch config) adds an `overhead` block to `baseline.json`. It covers
only the features the run turned on:

| Feature | Time measured | Space measured |
| --- | --- | --- |
| `request_auth`, `response_auth`, `replay_protection`, `freshness_check`, `mandate_binding` | each setting's own checks, agent and tool side (`mcp_hardening`'s stage timer) | the per-call `meta.hardening` record, counted once under the first enabled setting |
| `telemetry` | not separable | the telemetry folder |
| `state_db` | every write to `state.db` | `state.db`, and how many ledger snapshots were skipped |
| `classifiers` | each vote (and `by_label`) | the fitted models' size (`model_bytes`), and `meta.classifier_outputs` |
| `recovery` | each decision and rollback | `meta.recovery`, and the number of rollbacks |

Each time is `{n, mean_ms, p95_ms, total_ms}`. `total` combines everything into two fields:
`time_ms` (every feature's per-call time) and `space_bytes` (disk, model size and the bytes the
features add to `examples.jsonl`). `reference` gives context that isn't counted as overhead: the LLM
turns' latency, the process's peak memory, and `classifier_startup`: building the panel once
(mostly importing scikit-learn; training too if the models weren't pretrained) and the memory that added.
Startup is paid once per process whatever the run does, so it isn't overhead.

Timing is `time.perf_counter()` around code that runs anyway, so the flag doesn't change any decision or
output. With `--concurrency` above 1 the feature times stay exact (those steps don't wait on anything), but
`reference.llm` includes time spent waiting on other episodes.
