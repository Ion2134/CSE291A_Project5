# Archive: superseded results

Results from earlier iterations, kept so the project's history stays inspectable and reproducible. **The final
results are in [`../experiments/`](../experiments/).** Nothing in the code reads from here at run time, except three
test fixtures and three historical batch configs, listed at the end. Machine-readable version: [`index.json`](index.json).

Paths recorded *inside* archived files (manifests, `run_config.json` commands, `config.json` `runs_dir`) point to where
they were written at the time (`sim/testing/results/…`, `classifiers/*/archive/…`, other machines). Read them as
history. The archived sweep configs in `classifier_eval/configs/` were updated to read runs from `experiments/training_runs`.

## `classifier_eval/`: earlier unified-tester sweeps → superseded by [`experiments/classifier_eval`](../experiments/classifier_eval/)

Each folder has the same layout as the final sweep (`config.json`, `splits.json`, `data/`, `runs/`, `summary/SUMMARY.md`).
The config each one ran with is in `configs/<name>.json`. The pool grew as more simulator runs were added:

| Sweep | Runs | Pool rows / groups | Models | What it tested |
| --- | ---: | --- | --- | --- |
| `agent-v4` | 10 | 169 / 10 | mlp, stacking, laya | First multi-split comparison |
| `agent-v5` | 12 | 580 / 35 | mlp, stacking, laya | Larger pool |
| `agent-v6` | 12 | 580 / 35 | mlp, mlp_embed, knn, knn_embed, rules, rules_plus | Comparison features, rules and kNN |
| `agent-v7-logreg` | 27 | 2174 / 104 | logreg_checks, logreg_memory | Logistic regression, middleware view |
| `agent-v7-logreg-ngram` | 27 | 2174 / 104 | logreg_checks, logreg_memory | Same, with the `char_ngram` injection detector |
| `agent-v8-logreg` | 27 | 2174 / 104 | logreg_checks, logreg_memory | Same config as `agent-v7-logreg`, rerun later under a new name. Its `p42/f0/train.jsonl` trained the voters of the `hard5`/`hard6`/`core7` training batches |
| `agent-v8-gbm` | 27 | 2174 / 104 | gbm_*, logreg_* | Gradient boosting vs logreg |
| `agent-v9-current` | 35 | 2909 / 101 | rules, logreg_checks, gbm_checks | Tested only on the defended `hard6`/`core7` runs |
| `agent-v9-mixed` | 35 | 1932 / 108 | same | Same, excluding `initiate_transfer` calls (signed mandates cover them) |
| `agent-v9-oldreads` | 35 | 1932 / 101 | same | Same, but the test runs never train (`train_on_test_runs: false`) |

The tester writes to `experiments/classifier_eval/<name>/`. To re-summarize an archived sweep, copy its folder there first.

## `mlp_baseline/`: single-split comparisons → superseded by the unified tester

`agent-comparison/v1`–`v4` (one split each, so the results swung between versions), `banking-dev/` (the first one-run
experiment), `dataset-audit/`, `packaging-verification.json`, and `runs/combined-v5/` (a merged 580-row dataset).
Details: [`mlp_baseline/README.md`](mlp_baseline/README.md).

## `laya_finetuning/`: earlier Laya runs → superseded by Laya in [`experiments/classifier_eval`](../experiments/classifier_eval/)

| Path | What it is |
| --- | --- |
| `results/injection-seed42/` | The completed GPU run on the public injection task (reports, predictions, logs; no checkpoint) |
| `runs/banking-agent-combined-v4-seed42/` | Banking run on the single v4 split (configs and tokenizer; weights were never committed) |
| `data/agent-combined-v5/` | A newer banking split that no default uses (`agent-combined-v4`, the default, stays in the package) |
| `banking-dev/` | The old single-run schema example |
| `handoff-verification/` | Early dry runs and the offline test log |

## `recovery_models/agent-v8-p42-f0/` → superseded by [`experiments/ablation/ablation1/models/`](../experiments/ablation/ablation1/models/)

Pretrained `logreg_checks` / `logreg_memory` voters from the agent-v8 `p42/f0` training split (the example in
[`recovery/README.md`](../recovery/README.md#pretrained-classifiers)).

## Still referenced by code

| Archived file | Used by |
| --- | --- |
| `mlp_baseline/banking-dev/data/raw/` | `classifiers/mlp_baseline/tests/test_banking_{data,pipeline}.py` (real-run fixture) |
| `classifier_eval/agent-v6/data/p42/f0/test.jsonl` | `classifiers/mlp_baseline/tests/test_checks.py` (hand-rule accuracy on the pool it was tuned for) |
| `classifier_eval/agent-v8-logreg/data/p42/f0/train.jsonl` | `sim/agent_env/tests/test_overhead.py`; the historical `sim/agent_env/configs/batch-{hard5,hard6-newflags,core7-newflags}.json` |
