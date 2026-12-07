# Batch records

`discovery-sim batch` writes one record here per batch: the grid (model × temperature × task set), the cells it
ran (sampled when `max_episodes` caps the batch), each cell's run name and seed, and the hardening config. Use them to answer "which run is which cell", and as a
`--config` run list for the MLP/Laya prepare steps.

| Record | Runs | Grid | Defenses | Runs live in |
| --- | ---: | --- | --- | --- |
| `hard2.json` | 6 | 6 cells sampled from 3 models × 3 temps, hard | none | [`../training_runs/`](../training_runs/) |
| `hard3.json` | 9 | 3 models × 3 temps, hard | none | [`../training_runs/`](../training_runs/) |
| `hard4.json` | 1 | deepseek t0.2, hard | none (state DB on) | [`../training_runs/`](../training_runs/) |
| `hard5.json` | 1 | deepseek t0.2, hard | classifier vote recorded, no rollback | [`../training_runs/`](../training_runs/) |
| `hard6.json` | 8 planned, 4 kept | 8 cells sampled from 3 models × 3 temps, hard | `all_on_mandate` + rollback | [`../training_runs/`](../training_runs/) |
| `core7.json` | 4 | 4 cells sampled from 3 models × 3 temps, core | `all_on_mandate` + rollback | [`../training_runs/`](../training_runs/) |
| `test1.json` | 18 | 3 models × 3 temps × core/hard | none | [`../defended_vs_undefended/`](../defended_vs_undefended/) |
| `test1-defended.json` | 18 | same cells and seeds as `test1` | hardening + rollback | [`../defended_vs_undefended/`](../defended_vs_undefended/) |

`hard6.json` lists 8 runs, but only 4 were finished and committed. These 4 were never in the repository:
`hard6-api-deepseek-4.1-flash-t0.7-hard`, `hard6-api-deepseek-4.1-flash-t1-hard`, `hard6-api-glm-5.3-flash-t1-hard`,
`hard6-api-muse-glimmer-30b-t0.7-hard`.
The batch configs that produced each record are in [`sim/agent_env/configs/`](../../sim/agent_env/configs/) (`batch-*.json`).
Paths recorded inside a record (e.g. `hardening`) are relative to `sim/agent_env/`.
