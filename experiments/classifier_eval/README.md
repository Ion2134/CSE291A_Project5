# Classifier evaluation (`test1-holdout`)

## Question
Which monitor best tells, for each tool call, whether its output is correct and, if not, whether the **agent** or an
**adversary** caused the error? Tested on runs no model has seen.

## Result
Medians over the repeats, copied from [`test1-holdout/summary/SUMMARY.md`](test1-holdout/summary/SUMMARY.md)
(which also has means ± std, more metrics, and paired model-vs-model differences):

| Model | Repeats | cause macro-F1 | error AUROC | false alarm rate | missed error rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| majority | 2 | 0.300 | 0.500 | 0.000 | 1.000 |
| rules | 2 | 0.598 | 0.777 | 0.264 | 0.182 |
| rules_plus | 2 | 0.664 | 0.848 | 0.264 | 0.040 |
| knn | 2 | 0.701 | 0.851 | 0.141 | 0.244 |
| mlp | 2 | 0.756 | 0.903 | 0.075 | 0.296 |
| stacking | 2 | 0.736 | 0.900 | 0.107 | 0.265 |
| logreg_checks | 2 | 0.792 | 0.858 | 0.069 | 0.308 |
| **logreg_memory** | 2 | **0.857** | 0.955 | 0.069 | 0.138 |
| gbm_checks | 2 | 0.753 | 0.855 | 0.088 | 0.296 |
| gbm_memory | 2 | 0.815 | **0.961** | 0.088 | 0.128 |
| laya | 1 | 0.502 | 0.816 | 0.077 | 0.558 |

`logreg_memory` and `gbm_memory` lead. They add two memory features built from the training rows
(`balance_unseen`, `empty_transfer_output`), and the [logreg README](../../classifiers/logreg_baseline/README.md) says to read them as an
upper bound: those checks were found by inspecting folds, and the balance check relies on the simulator's seeded balances.
Among the `_checks` models (no memory), `logreg_checks` has the best cause macro-F1. Laya
finished only split seed 42 (1 repeat); its seed-43 folds were never run. Metric definitions:
[`classifiers/mlp_baseline/src/mlp_baseline/metrics.py:83`](../../classifiers/mlp_baseline/src/mlp_baseline/metrics.py) (`evaluate`).

## Setup
- **Pool:** 5,164 unique tool calls in 107 request groups (`none` 4,315, `agent` 425, `adversary` 424). Pooled from the
  42 [training runs](../training_runs/) plus the 18 undefended `test1-*` runs in
  [`../defended_vs_undefended/`](../defended_vs_undefended/).
- **Held out:** calls are tested only on `test1-*` rows (`test_runs`), and `test1-*` rows never train
  (`train_on_test_runs: false`). A request group is never on both sides of a fold.
- **Splits:** split seeds 42 and 43, `k = 2` folds each. One repeat = one split seed, both folds pooled. Training seed 42.
- **View:** every model sees the **middleware view** (`--view middleware`: no ledger snapshot, no received args), which is
  what a deployed monitor can see. Calls already blocked by MCP hardening are excluded (`exclude_hardening_blocked`).
- **Config:** [`sim/testing/configs/test1-holdout.json`](../../sim/testing/configs/test1-holdout.json) (a copy is in `test1-holdout/config.json`).

## Files
| Path | Contents |
| --- | --- |
| `test1-holdout/config.json` | The config the sweep ran with |
| `test1-holdout/splits.json` | Pool statistics, fold assignment (request groups per fold), data fingerprint |
| `test1-holdout/data/p<split seed>/f<fold>/` | `train.jsonl`, `val.jsonl`, `test.jsonl`: the exact files every model got. Rows keep their original `meta.source_runs` names (`runs/…`, `tests/non_ablation/…`), from before the folders moved |
| `test1-holdout/runs/<model>/p<s>_f<f>_t<seed>/` | One unit: `predictions.jsonl`, `metrics.json`, `run_config.json` (exact command), `log.txt`, `native/` (the model's own output) |
| `test1-holdout/summary/` | `SUMMARY.md`, `summary.json`, `results.csv`, `raw/` (every repeat, every fold, every paired difference) |

Earlier sweeps on smaller pools (agent-v4 … agent-v9) are in [`../../archive/classifier_eval/`](../../archive/classifier_eval/).

## Reproduce
From the repository root with the `mlp_baseline` venv (Laya needs its own GPU venv; see its README):
```bash
P=classifiers/mlp_baseline/.venv/bin/python
$P sim/testing/sweep.py run       --config sim/testing/configs/test1-holdout.json --model all   # finished units are skipped
$P sim/testing/sweep.py summarize --config sim/testing/configs/test1-holdout.json               # rewrites summary/
```
To rerun from scratch, copy the config with a new `name`; results go to `experiments/classifier_eval/<name>/`.

## Produced by
- [`sim/testing/sweep.py`](../../sim/testing/sweep.py): `splits`, `run`, `summarize` ([tester README](../../sim/testing/README.md))
- [`sim/testing/sweep_helpers/splits.py:45`](../../sim/testing/sweep_helpers/splits.py): pooling and fold assignment
- [`sim/testing/sweep_helpers/summary.py`](../../sim/testing/sweep_helpers/summary.py): medians and paired differences
- Each model's own `fit_predict` in [`classifiers/`](../../classifiers/) (logreg, gbm, knn, mlp/stacking/rules, laya)
