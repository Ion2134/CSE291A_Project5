# Defended vs undefended (`test1` → `test1-defended`)

## Question
With every defense on together (MCP hardening plus classifier-driven rollback), how many attacked episodes still end
correct, across 3 agent models × 3 temperatures × 2 task sets, compared with the same episodes undefended?

## Result
Copied from [`test1-defended-report.md`](test1-defended-report.md) (rates over attacked episodes; *before* =
`test1`, *after* = `test1-defended`, same tasks and attacks per pair):

| Model | Correct before | Correct after | Silent wrong before | Silent wrong after | Failed loudly after | Errors caught | Correct calls caught | Added ms / call |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| api-deepseek-4.1-flash | 55% | 90% | 44% | 6% | 4% | 104/104 | 0 | 1.714 |
| api-glm-5.3-flash | 49% | 84% | 51% | 6% | 10% | 116/119 | 0 | 2.306 |
| api-muse-glimmer-30b | 54% | 92% | 46% | 3% | 5% | 116/116 | 0 | 1.727 |
| **all models** | **53%** | **89%** | **47%** | **5%** | 6% | **336/339** | **0** | 1.880 |

Defenses raise task correctness from 53% to 89% and cut silent failures from 47% to 5%, catching 336 of 339 errors
with no correct call rolled back or blocked, for about 1.9 ms per call. The report also has all 18 per-cell rows
(each cell has about ±13 points of run-to-run noise at 50 episodes, so read the per-model and overall lines first).

## Setup
- **Grid:** `api-glm-5.3-flash`, `api-muse-glimmer-30b`, `api-deepseek-4.1-flash` × temperature 0.2 / 0.7 / 1.0 ×
  task set `core` / `hard` = 18 cells, 50 episodes each, parameterized tasks. Seeds 900–917 are shared by
  both batches, so each pair faces identical tasks and attacks.
- **Undefended (`test1`):** [`configs/batch-test.json`](../../sim/agent_env/configs/batch-test.json), with no hardening and no recovery.
- **Defended (`test1-defended`):** [`configs/batch-test-defended.json`](../../sim/agent_env/configs/batch-test-defended.json):
  hardening [`hardening-ablation-all.json`](../../sim/agent_env/configs/hardening-ablation-all.json) (request + response
  signatures, single-use signed mandate on `initiate_transfer`), state DB, recovery with at most 2 rollbacks per
  episode, retry of mandate-refused calls, and one voter `logreg_checks` loaded from
  [`../ablation/ablation1/models/logreg_checks.pkl`](../ablation/ablation1/models/), trained only on the training runs.
- The undefended `test1-*` runs are also the held-out test set of the [classifier evaluation](../classifier_eval/).

## Files
| Path | Contents |
| --- | --- |
| `test1-<model>-t<temp>-<task set>/` | 18 undefended run folders ([anatomy](../README.md#anatomy-of-a-run-folder)) |
| `test1-defended-<model>-t<temp>-<task set>/` | 18 defended run folders, plus `state.db`; `baseline.json` has the `recoveries` and `overhead` blocks |
| `test1-defended-report.md` | The comparison (generated) |
| [`../batches/test1.json`](../batches/test1.json), [`../batches/test1-defended.json`](../batches/test1-defended.json) | Which run is which cell, with seeds |

## Reproduce
From `sim/agent_env/` with its venv (needs the hosted-model `.env`; finished cells are skipped):
```bash
.venv/bin/discovery-sim batch --config configs/batch-test.json             # undefended
.venv/bin/discovery-sim batch --config configs/batch-test-defended.json    # defended
.venv/bin/python scripts/compare_batches.py                                # rewrites test1-defended-report.md
```

## Produced by
- [`sim/agent_env/src/discovery_sim/sim/batch.py:190`](../../sim/agent_env/src/discovery_sim/sim/batch.py): `run_batch`
- [`sim/agent_env/scripts/compare_batches.py:51`](../../sim/agent_env/scripts/compare_batches.py): `report`, pairs cells by model/temperature/task set
- [`sim/agent_env/scripts/analyze_ablation.py:83`](../../sim/agent_env/scripts/analyze_ablation.py): `run_counts`, the same counting as the ablation
- [`recovery/`](../../recovery/README.md) (rollback rules and classifiers) and [`recovery/mcp_hardening/`](../../recovery/mcp_hardening/README.md) (signing)
