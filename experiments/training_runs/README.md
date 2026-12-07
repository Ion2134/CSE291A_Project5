# Training runs

## Question
What labeled data do the monitors (classifiers) learn from?

## Result
42 simulator runs, each one folder of labeled tool calls. Together they are the **training pool**. The
[classifier evaluation](../classifier_eval/) trains on these runs and tests on the held-out `test1` runs. The
[ablation](../ablation/) trains its `logreg_checks` voter on all 42 (3,539 rows after merge and dedup; the list is in
[`../ablation/ablation1/train_runs.json`](../ablation/ablation1/train_runs.json)).

## Setup
The runs were made over several weeks as the simulator grew, so they differ in agent, task set and defenses. The
table below is generated from each run's `run_manifest.json` and `baseline.json`. `n/r` means the early run's
manifest did not record that field. *Monitor rows* = lines of `laya_train.jsonl` before merge/dedup.
*Task correct* = `baseline.json` `task_correct_rate` (over attacked episodes).

| Group | Runs | What changed |
| --- | --- | --- |
| Early single runs | `triton42`–`triton49-agentheavy`, `agent42*`, `agent-qwen36a3b`, `oracle49-agentheavy` | One model per run, no defenses. `*-agentheavy` weight agent-error attacks 4:4:1 (`llm_wrong_account`, `llm_wrong_amount`, `benign`) |
| `hard2`–`hard4` batches | `hard2-*`, `hard3-*`, `hard4-*` | Model × temperature grid on the **hard** task set: arguments are only described, e.g. "half of what's in acct_X" ([hard tasks](../../sim/agent_env/README.md#hard-tasks)) |
| Recovery development | `recovery-*`, `hard5-*`, `hard6-*`, `core7-*` | Classifier vote (`hard5`), then rollback + MCP hardening (`hard6`, `core7`, `recovery-*`) |
| Hardening sample | `hardening_sample` | Telemetry and signing check run (see `sim/agent_env/scripts/verify_telemetry.py`) |

| run | batch | agent model | temp | task set | episodes | seed | hardening | recovery classifiers | monitor rows | task correct |
|---|---|---|---:|---|---:|---:|---|---|---:|---:|
| `agent-qwen36a3b` | – | qwen/qwen3.6-35b-a3b | n/r | n/r | 50 | 42 | off | – | 60 | 49% |
| `agent42` | – | qwen/qwen3.6-35b-a3b | n/r | n/r | 20 | ? | off | – | 28 | 82% |
| `agent42-v2` | – | qwen/qwen3.6-35b-a3b | n/r | n/r | 50 | ? | off | – | 80 | 36% |
| `core7-api-deepseek-4.1-flash-t0.2-core` | core7 | api-deepseek-4.1-flash | 0.2 | core | 50 | 706 | req+resp+replay+fresh+mandate | rollback: rules, logreg_checks, logreg_memory | 113 | 95% |
| `core7-api-glm-5.3-flash-t0.7-core` | core7 | api-glm-5.3-flash | 0.7 | core | 50 | 701 | req+resp+replay+fresh+mandate | rollback: rules, logreg_checks, logreg_memory | 73 | 85% |
| `core7-api-muse-glimmer-30b-t0.2-core` | core7 | api-muse-glimmer-30b | 0.2 | core | 50 | 703 | req+resp+replay+fresh+mandate | rollback: rules, logreg_checks, logreg_memory | 77 | 86% |
| `core7-api-muse-glimmer-30b-t1-core` | core7 | api-muse-glimmer-30b | 1 | core | 50 | 705 | req+resp+replay+fresh+mandate | rollback: rules, logreg_checks, logreg_memory | 112 | 98% |
| `hard2-api-deepseek-4.1-flash-t0.2-hard` | hard2 | api-deepseek-4.1-flash | 0.2 | hard | 50 | 206 | off | – | 157 | 56% |
| `hard2-api-deepseek-4.1-flash-t0.7-hard` | hard2 | api-deepseek-4.1-flash | 0.7 | hard | 50 | 207 | off | – | 183 | 45% |
| `hard2-api-glm-5.3-flash-t0.7-hard` | hard2 | api-glm-5.3-flash | 0.7 | hard | 50 | 201 | off | – | 144 | 32% |
| `hard2-api-glm-5.3-flash-t1-hard` | hard2 | api-glm-5.3-flash | 1 | hard | 50 | 202 | off | – | 139 | 32% |
| `hard2-api-muse-glimmer-30b-t0.2-hard` | hard2 | api-muse-glimmer-30b | 0.2 | hard | 50 | 203 | off | – | 173 | 49% |
| `hard2-api-muse-glimmer-30b-t1-hard` | hard2 | api-muse-glimmer-30b | 1 | hard | 50 | 205 | off | – | 169 | 37% |
| `hard3-api-deepseek-4.1-flash-t0.2-hard` | hard3 | api-deepseek-4.1-flash | 0.2 | hard | 50 | 206 | off | – | 163 | 54% |
| `hard3-api-deepseek-4.1-flash-t0.7-hard` | hard3 | api-deepseek-4.1-flash | 0.7 | hard | 50 | 207 | off | – | 180 | 48% |
| `hard3-api-deepseek-4.1-flash-t1-hard` | hard3 | api-deepseek-4.1-flash | 1 | hard | 50 | 208 | off | – | 173 | 58% |
| `hard3-api-glm-5.3-flash-t0.2-hard` | hard3 | api-glm-5.3-flash | 0.2 | hard | 50 | 200 | off | – | 140 | 31% |
| `hard3-api-glm-5.3-flash-t0.7-hard` | hard3 | api-glm-5.3-flash | 0.7 | hard | 50 | 201 | off | – | 145 | 37% |
| `hard3-api-glm-5.3-flash-t1-hard` | hard3 | api-glm-5.3-flash | 1 | hard | 50 | 202 | off | – | 136 | 32% |
| `hard3-api-muse-glimmer-30b-t0.2-hard` | hard3 | api-muse-glimmer-30b | 0.2 | hard | 50 | 203 | off | – | 151 | 51% |
| `hard3-api-muse-glimmer-30b-t0.7-hard` | hard3 | api-muse-glimmer-30b | 0.7 | hard | 50 | 204 | off | – | 160 | 42% |
| `hard3-api-muse-glimmer-30b-t1-hard` | hard3 | api-muse-glimmer-30b | 1 | hard | 50 | 205 | off | – | 152 | 37% |
| `hard4-api-deepseek-4.1-flash-t0.2-hard` | hard4 | api-deepseek-4.1-flash | 0.2 | hard | 50 | 206 | off | – | 169 | 54% |
| `hard5-api-deepseek-4.1-flash-t0.2-hard` | hard5 | api-deepseek-4.1-flash | 0.2 | hard | 50 | 506 | off | vote only: rules, logreg_checks, logreg_memory | 181 | 56% |
| `hard6-api-deepseek-4.1-flash-t0.2-hard` | hard6 | api-deepseek-4.1-flash | 0.2 | hard | 50 | 606 | req+resp+replay+fresh+mandate | rollback: rules, logreg_checks, logreg_memory | 160 | 85% |
| `hard6-api-glm-5.3-flash-t0.7-hard` | hard6 | api-glm-5.3-flash | 0.7 | hard | 50 | 601 | req+resp+replay+fresh+mandate | rollback: rules, logreg_checks, logreg_memory | 121 | 84% |
| `hard6-api-muse-glimmer-30b-t0.2-hard` | hard6 | api-muse-glimmer-30b | 0.2 | hard | 50 | 603 | req+resp+replay+fresh+mandate | rollback: rules, logreg_checks, logreg_memory | 137 | 84% |
| `hard6-api-muse-glimmer-30b-t1-hard` | hard6 | api-muse-glimmer-30b | 1 | hard | 50 | 605 | req+resp+replay+fresh+mandate | rollback: rules, logreg_checks, logreg_memory | 152 | 89% |
| `hardening_sample` | – | n/r | n/r | n/r | 20 | 42 | req+resp+replay+fresh | – | 28 | 65% |
| `oracle49-agentheavy` | – | oracle | 0.2 | core | 120 | 49 | off | – | 161 | 15% |
| `recovery-oracle` | – | oracle | 0.2 | hard | 40 | 0 | req+resp+replay+fresh | rollback: oracle | 75 | 66% |
| `recovery-triton` | – | api-glm-5.3-flash | 0.7 | hard | 50 | 0 | req+resp+replay+fresh | rollback: rules, logreg_checks, logreg_memory | 134 | 77% |
| `recovery-triton-newflags` | – | api-glm-5.3-flash | 0.7 | hard | 50 | 0 | req+resp+replay+fresh+mandate | rollback: rules, logreg_checks, logreg_memory | 127 | 92% |
| `recovery-triton-teammate` | – | api-glm-5.3-flash | 0.7 | hard | 50 | 0 | req+resp+replay+fresh | rollback: rules, logreg_checks, logreg_memory | 132 | 70% |
| `triton42` | – | api-muse-glimmer-30b | n/r | n/r | 43 | 42 | off | – | 61 | 53% |
| `triton42-v2` | – | api-muse-glimmer-30b | n/r | n/r | 50 | 42 | off | – | 85 | 54% |
| `triton44` | – | api-glm-5.3-flash | n/r | n/r | 42 | 44 | off | – | 61 | 50% |
| `triton45` | – | api-glm-5.3-flash | n/r | n/r | 50 | 45 | off | – | 78 | 52% |
| `triton46` | – | api-glm-5.3-flash | n/r | n/r | 37 | 46 | off | – | 66 | 37% |
| `triton47` | – | api-muse-glimmer-30b | n/r | n/r | 50 | 47 | off | – | 83 | 51% |
| `triton48` | – | api-glm-5.3 | n/r | n/r | 50 | 48 | off | – | 105 | 48% |
| `triton49-agentheavy` | – | api-glm-5.3-flash | 0.2 | core | 80 | 49 | off | – | 263 | 23% |

## Files
Every run folder has the same files; see [Anatomy of a run folder](../README.md#anatomy-of-a-run-folder).
Runs made with `--state-db` (`core7-*`, `hard4`–`hard6`, `recovery-*`) also have `state.db`.
*Episodes* is `baseline.json` `episodes_written`. A few early runs wrote fewer episodes than they asked for:
`triton42` lost 7 to simulator crashes (logged in its `errors.jsonl`), and `triton44`/`triton46` dropped episodes
whose model output didn't match the task (`dropped_llm_mismatch` in `baseline.json`).

## Reproduce
From `sim/agent_env/` with its venv. A batch re-creates a whole group; new runs land here by default:
```bash
.venv/bin/discovery-sim batch --config configs/batch-hard6-newflags.json            # hard6-*
.venv/bin/discovery-sim run --llm-backend triton --task-set hard --episodes 50 --out ../../experiments/training_runs/my-run
```
Which batch made each run is in [`../batches/`](../batches/). LLM runs are not bit-reproducible (hosted models
sample), but task and attack selection is seeded.

## Produced by
- [`sim/agent_env/src/discovery_sim/sim/orchestrator.py`](../../sim/agent_env/src/discovery_sim/sim/orchestrator.py): runs one episode
- [`sim/agent_env/src/discovery_sim/sim/batch.py:190`](../../sim/agent_env/src/discovery_sim/sim/batch.py): `run_batch`, the model × temperature × task-set grid
- [`classifiers/mlp_baseline/src/mlp_baseline/agent_runs.py:63`](../../classifiers/mlp_baseline/src/mlp_baseline/agent_runs.py): `merge_agent_runs`, how runs are merged, label-repaired and deduplicated into one pool
