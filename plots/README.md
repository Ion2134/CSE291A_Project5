# Plots

Figures for the final results. The scripts only read `../experiments/`; figures go to `figures/` (PNG and PDF).

| Script | Figure | Data |
| --- | --- | --- |
| `plot_classifiers.py` | Cause macro-F1 per monitor, and false-alarm vs missed-error rate | `experiments/classifier_eval/test1-holdout/summary/` |
| `plot_ablation_hardening.py` | Each hardening config (recovery off): correct, silent wrong, errors caught, added ms/call | `experiments/ablation/ablation1/hardening/` |
| `plot_ablation_recovery.py` | Each rollback cap (hardening off): correct, silent wrong, errors caught, correct calls rolled back | `experiments/ablation/ablation1/recovery/` |
| `plot_models_by_temp.py` | Each agent model across temperatures, undefended vs all defenses on | `experiments/defended_vs_undefended/` |
| `plot_outcomes.py` | How attacked episodes ended (correct / failed loudly / silent wrong), per model | `experiments/defended_vs_undefended/` |
| `plot_cost_benefit.py` | Added ms per call vs drop in silent wrong, for every defense config | both of the above |

`common.py` holds the paths, colors, model names and data loading. Counts come from
`sim/agent_env/scripts/analyze_ablation.py` (`run_counts`), so the numbers match the reports in `experiments/`.
Rates are pooled over core and hard.

## Run

```bash
cd plots
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # once
.venv/bin/python plot_all.py                 # every figure
.venv/bin/python plot_outcomes.py            # just one
```
