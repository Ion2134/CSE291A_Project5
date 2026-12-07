# Gradient-boosted-trees monitor (`gbm_checks`, `gbm_memory`)

Gradient-boosted trees (scikit-learn `HistGradientBoostingClassifier`) on **exactly the features of the
[logistic-regression monitor](../logreg_baseline/README.md)**. These are the 12 comparison flags and the 4 hard-task flags,
plus, for `gbm_memory`, the two memory features. Only the learner changes. Trees can combine flags (e.g. "the amount was
described *and* it differs from the mandate"), while a linear model can only add them up.

| Model | Features | Same inputs as |
| --- | --- | --- |
| `gbm_checks` | 16 flags | `logreg_checks` |
| `gbm_memory` | 16 flags + `balance_unseen`, `empty_transfer_output` | `logreg_memory` (an upper bound for the same reason) |

The settings are fixed and untuned (`DEFAULT_PARAMS` in `gbm.py`): shallow trees, a slow learning rate and a minimum leaf
size, with no early stopping, so a fit is deterministic for a seed.

Results next to every other monitor: [`experiments/classifier_eval/`](../../experiments/classifier_eval/).

## Usage

The unified tester calls it once per fold ([`sim/testing/`](../../sim/testing/README.md)). To run it by hand, from the repository
root with the `mlp_baseline` venv:
```bash
classifiers/mlp_baseline/.venv/bin/python classifiers/gbm_baseline/fit_predict.py --model gbm_checks \
  --train train.jsonl --validation val.jsonl --test test.jsonl --out runs/fold --view middleware
```
Same inputs, outputs and flags as `logreg_baseline/fit_predict.py`.

| File | What it does |
| --- | --- |
| `gbm.py` | `fit_gbm`, `fit_predict`; imports the shared features from `../logreg_baseline/logreg.py` |
| `fit_predict.py` | Command line for one tester fold |
| `tests/` | `classifiers/mlp_baseline/.venv/bin/python -m pytest -q classifiers/gbm_baseline/tests` |
