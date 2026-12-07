# Experiments: start here

Every generated result of the project lives in this folder. The code that produced it is in `sim/`, `classifiers/` and
`recovery/`. Superseded results are in [`../archive/`](../archive/). A machine-readable version of this page is
[`index.json`](index.json).

## The pipeline

```
training_runs/ ──► classifier_eval/ ──► ablation/ ──► defended_vs_undefended/
 simulator data     which monitor?       which defense?   all defenses on, full grid
 (42 runs)          (test1-holdout)      (ablation1)      (test1 vs test1-defended)
```

1. The **simulator** runs an LLM banking agent while injecting attacks, and labels every tool call ([`training_runs/`](training_runs/)).
2. **Classifier evaluation:** every monitor trains on those runs and is scored on held-out runs ([`classifier_eval/`](classifier_eval/)).
3. **Ablation:** each defense is switched on alone (MCP hardening configs, then rollback limits) ([`ablation/`](ablation/)).
4. **Defended vs undefended:** the same 18-cell grid of agents, run without and with all defenses ([`defended_vs_undefended/`](defended_vs_undefended/)).

## Results at a glance

| Experiment | Question | Headline (copied from the report) | Full report |
| --- | --- | --- | --- |
| [Classifier eval](classifier_eval/) | Which monitor best labels a call as correct / agent error / adversary? | `logreg_memory` cause macro-F1 **0.857**, error AUROC 0.955; `logreg_checks` (no memory) 0.792; Laya 0.502 | [`SUMMARY.md`](classifier_eval/test1-holdout/summary/SUMMARY.md) |
| [Ablation: hardening](ablation/) | Which MCP hardening checks catch attacks? | `all`: silent wrong 35% → **8%**, 25/30 errors caught, 0 false positives, +0.156 ms/call | [`report.md`](ablation/ablation1/report.md) |
| [Ablation: recovery](ablation/) | How many rollbacks per episode? | `rollback_1`: correct 62% → **81%**, 23/33 errors caught, 9 correct calls rolled back | [`report.md`](ablation/ablation1/report.md) |
| [Defended vs undefended](defended_vs_undefended/) | Do all defenses together fix the agent's failures? | correct **53% → 89%**, silent wrong 47% → 5%, 336/339 errors caught, 0 false positives, +1.88 ms/call | [`test1-defended-report.md`](defended_vs_undefended/test1-defended-report.md) |

Each experiment README has the same sections: **Question · Result · Setup · Files · Reproduce · Produced by**.

## Folder map

| Folder | Contents |
| --- | --- |
| [`training_runs/`](training_runs/) | 42 simulator runs: the monitors' training pool (table of every run in its README) |
| [`batches/`](batches/) | Batch records: which run is which model / temperature / task set / seed |
| [`classifier_eval/test1-holdout/`](classifier_eval/) | Folds, every model's predictions and metrics, summary tables |
| [`ablation/ablation1/`](ablation/) | 22 ablation runs, the pretrained voter `models/logreg_checks.pkl`, `report.md` |
| [`defended_vs_undefended/`](defended_vs_undefended/) | 18 `test1-*` + 18 `test1-defended-*` runs, `test1-defended-report.md` |

Three released artifacts stay inside their packages, because the code loads them by default and verifies them:
the injection detector's data ([`classifiers/mlp_baseline/data/injection/`](../classifiers/mlp_baseline/data/injection/)) and
checkpoints ([`classifiers/mlp_baseline/experiments/injection/`](../classifiers/mlp_baseline/experiments/injection/), used by
`stacking`; see the [MLP report](../classifiers/mlp_baseline/REPORT.md)), and Laya's default banking split
([`classifiers/laya_finetuning/data/agent-combined-v4/`](../classifiers/laya_finetuning/data/agent-combined-v4/)).

## Anatomy of a run folder

Every folder under `training_runs/`, `ablation/ablation1/*/` and `defended_vs_undefended/` is one simulator run with
the same files. The full field reference is [`sim/agent_env/README.md#output-files`](../sim/agent_env/README.md#output-files)
and [`recovery/README.md#where-it-shows-up`](../recovery/README.md#where-it-shows-up).

| File | One row per | What it holds |
| --- | --- | --- |
| `run_manifest.json` | run | Every setting: model, temperature, task set, seed, hardening, classifiers, recovery |
| `baseline.json` | run | Outcome rates over attacked episodes (`task_correct_rate`, `silent_wrong_rate`, …); `recoveries` and `overhead` blocks when on |
| `episodes.jsonl` | episode | Attack operator and hop, `task_correct`, `silent_wrong`, `hard_fail` |
| `examples.jsonl` | tool call | Structured state, `label` (`output_correct`, `cause`), `meta` (operator, hardening, classifier outputs, recovery decision) |
| `laya_train.jsonl` | tool call | The monitor's input: `state` text, `questions`, `expected` labels |
| `questions.json` | run | The two monitor questions |
| `state.db` | step | SQLite record of every step (with `--state-db`; needed for rollback) |
| `telemetry/part-*.parquet` | span | OpenTelemetry GenAI spans of every LLM turn and tool call ([schema](../recovery/mcp_hardening/README.md)) |

Paths recorded inside generated files (`out_dir`, `telemetry_dir`, `run_config.json` commands, `meta.source_runs`) are
where the file was first written, often on another machine or under the old `sim/agent_env/data/` layout. They are a
historical record. Don't rewrite them.
