# Ablation of the defenses (`ablation1`)

## Question
How much does each defense contribute on its own? There are two sub-ablations:
- **Hardening:** which MCP signing and mandate checks catch attacks (recovery off)?
- **Recovery:** how many classifier-driven rollbacks per episode (`max_recoveries`, the "#retries") work best (hardening off)?

## Result
Copied from [`ablation1/report.md`](ablation1/report.md) (rates over attacked episodes; counts add up both task sets):

| Sub-ablation | Config | Correct (all) | Silent wrong (all) | Errors caught | Correct calls caught | Added ms / call |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| hardening | none | 63% | 35% | 0/33 | 0 | 0.000 |
| hardening | request | 62% | 32% | 4/35 | 0 | 0.064 |
| hardening | response | 63% | 16% | 16/31 | 0 | 0.083 |
| hardening | mandate | 63% | 30% | 6/31 | 0 | 0.054 |
| hardening | mandate_single | 62% | 28% | 8/33 | 0 | 0.060 |
| hardening | request_response | 62% | 13% | 20/31 | 0 | 0.137 |
| hardening | **all** | 62% | **8%** | **25/30** | 0 | 0.156 |
| recovery | none | 62% | 37% | 0/33 | 0 | 0.000 |
| recovery | **rollback_1** | **81%** | 19% | 23/33 | 9 | 1.802 |
| recovery | rollback_2 | 80% | 20% | 23/31 | 12 | 1.651 |
| recovery | rollback_4 | 76% | 24% | 25/34 | 14 | 1.698 |

Hardening alone turns silent failures into loud ones: `all` catches 25 of 30 errors with no false positives, but
task correctness stays flat. Recovery alone raises correctness (62% → 81%) but rolls back some correct calls
(9–14), and allowing more rollbacks per episode adds false positives without adding correct tasks. The report also has
per-task-set columns, blocked/rolled-back counts, added KB and LLM latency. The planned `final` stage (best of
each on vs everything off) was not run here. [`../defended_vs_undefended/`](../defended_vs_undefended/) is the full-grid version of that comparison.

## Setup
- **Agent:** `api-deepseek-4.1-flash`, temperature 0.7, 50 episodes per config per task set (`core`, `hard`),
  parameterized task sample, seed 2042 for every config, so all configs see the same tasks and attacks.
- **Hardening configs** ([`run_ablation.py:77`](../../sim/agent_env/scripts/run_ablation.py)): `request` / `response` = request /
  response signatures; `mandate` = the user's signed mandate binds `initiate_transfer`; `_single` = single-use mandate;
  `all` = all four. Replay and freshness checks are off in every row (no simulated attack replays or delays a call), and telemetry is on.
- **Recovery configs** ([`run_ablation.py:87`](../../sim/agent_env/scripts/run_ablation.py)): `rollback_N` = roll back flagged calls,
  at most N per episode. One voter: `logreg_checks`, trained once on all 42 [training runs](../training_runs/) (3,539 rows
  after merge/dedup, 5,287 raw), saved in `ablation1/models/`. Rollback rules: [`recovery/README.md`](../../recovery/README.md#when-a-call-is-rolled-back-recoverypy).

## Files
| Path | Contents |
| --- | --- |
| `ablation1/report.md` | All tables (generated) |
| `ablation1/hardening/<config>-<core\|hard>/` | 14 run folders ([anatomy](../README.md#anatomy-of-a-run-folder)) |
| `ablation1/recovery/<config>-<core\|hard>/` | 8 run folders, plus `state.db` (needed for rollback) |
| `ablation1/models/logreg_checks.pkl` | The pretrained voter (also used by the defended runs) |
| `ablation1/train.jsonl`, `train_runs.json` | Its merged training rows and the runs they came from |

## Reproduce
From `sim/agent_env/` with its venv. Finished runs are skipped, so these only fill in what's missing:
```bash
.venv/bin/python scripts/run_ablation.py hardening       # 7 configs x 2 task sets
.venv/bin/python scripts/run_ablation.py recovery        # 4 configs x 2 task sets
.venv/bin/python scripts/analyze_ablation.py             # rewrites ablation1/report.md
```
Use `--name <new>` for a fresh ablation and `--dry-run` to list runs. More options: [`recovery/COMMANDS.md`](../../recovery/COMMANDS.md#ablation).

## Produced by
- [`sim/agent_env/scripts/run_ablation.py`](../../sim/agent_env/scripts/run_ablation.py): configs (lines 77–92), paths (`Paths`, line 123)
- [`sim/agent_env/scripts/analyze_ablation.py:83`](../../sim/agent_env/scripts/analyze_ablation.py): `run_counts`, what each column counts
- [`recovery/recovery.py:61`](../../recovery/recovery.py): `RecoveryPolicy`, when a call is rolled back
- [`recovery/mcp_hardening/`](../../recovery/mcp_hardening/README.md): the signing and mandate checks
