# CSE291A Project 5: monitoring a banking agent's tool calls

A banking agent (an LLM) completes requests by calling bank and payment tools, while a simulator
injects attacks into some calls. A **monitor** reads one tool call at a time and answers:

- **output_correct**: did this call produce the result the user's mandate called for?
- **cause**: if not, was it the `agent`'s mistake or an `adversary`'s tampering (`none` if correct)?

We generate labeled data with the simulator, train and compare monitors on the same
cross-validation splits, and use them in the loop to roll bad calls back while the agent runs.

## How one tool call flows through the defenses

Every tool call passes through three defense layers. Red boxes are where the simulator attacks (one hop per
episode). Details: [hardening checks](recovery/mcp_hardening/README.md),
[monitors](recovery/README.md#the-classifiers-recovery_classifierspy),
[rollback rules](recovery/README.md#the-flow-of-one-tool-call).

```mermaid
flowchart LR
    LM["Agent LM<br/>plans a tool call"] --> A2A["A2A transport"]
    A2A --> H1["Hardening:<br/>request checks"]
    H1 --> TOOL["MCP tool<br/>runs"]
    TOOL --> H2["Hardening:<br/>response check"]
    H2 --> MON["Monitor<br/>votes on the call"]
    MON --> REC["Recovery<br/>keep or roll back"]
    REC --> LM

    H1 -. "block" .-> LM

    ATK1["LM attack"]:::attack -.-> LM
    ATK2["A2A attack"]:::attack -.-> A2A
    ATK3["MCP attack"]:::attack -.-> TOOL

    classDef attack fill:#fbd5d5,stroke:#b42318,stroke-dasharray:4 3
    classDef defense fill:#e1ecfd,stroke:#1f5fbf
    class H1,H2,MON,REC defense
```

## Repository map

```
experiments/   RESULTS: every final experiment, with a README per experiment   ← start here
archive/       superseded results from earlier iterations (kept for the record)
sim/           the simulator (agent_env/) and the unified classifier tester (testing/)
classifiers/   the monitors: rules, logreg, gbm, knn, mlp/stacking, Laya
recovery/      rollback rules and classifier voting, plus state_db/ and mcp_hardening/
AGENTS.md      a short guide for coding agents working in this repository
```

**Code lives in `sim/`, `classifiers/` and `recovery/`. Generated data lives in `experiments/` (final) and `archive/`
(superseded).** New runs go to `experiments/` by default.

## Where are the results?

| Experiment | Question | Headline | Details |
| --- | --- | --- | --- |
| Classifier evaluation | Which monitor best labels each call on held-out runs? | `logreg_memory` cause macro-F1 0.857 (`logreg_checks` 0.792, mlp 0.756, Laya 0.502) | [`experiments/classifier_eval/`](experiments/classifier_eval/README.md) |
| Ablation: hardening | Which MCP signing / mandate checks catch attacks? | all checks: silent wrong 35% → 8%, 25/30 errors caught, 0 false positives | [`experiments/ablation/`](experiments/ablation/README.md) |
| Ablation: recovery | How many classifier-driven rollbacks per episode? | 1 rollback: correct 62% → 81% | [`experiments/ablation/`](experiments/ablation/README.md) |
| Defended vs undefended | All defenses on, 3 models × 3 temperatures × 2 task sets | correct 53% → 89%, silent wrong 47% → 5%, 336/339 errors caught | [`experiments/defended_vs_undefended/`](experiments/defended_vs_undefended/README.md) |

The overview, the pipeline and the format of a run folder are in [`experiments/README.md`](experiments/README.md).
A machine-readable index is in [`experiments/index.json`](experiments/index.json).

## Code layout

Each subfolder is its own project with its own README. `CSE291A_Project5.code-workspace` (local, not committed) opens
them all in VS Code with the right interpreter per folder.

| Folder | What it does | Details |
| --- | --- | --- |
| [`sim/agent_env/`](sim/agent_env/) | Simulator: runs the agent on banking tasks with attacks and writes labeled data | [README](sim/agent_env/README.md) |
| [`sim/testing/`](sim/testing/) | Unified tester: trains and scores every monitor over many splits and seeds | [README](sim/testing/README.md) |
| [`classifiers/mlp_baseline/`](classifiers/mlp_baseline/) | CPU baselines: the injection detector, the `mlp` / `stacking` / `rules` monitors, shared checks and metrics | [README](classifiers/mlp_baseline/README.md) |
| [`classifiers/logreg_baseline/`](classifiers/logreg_baseline/) | Logistic regression on the comparison features | [README](classifiers/logreg_baseline/README.md) |
| [`classifiers/gbm_baseline/`](classifiers/gbm_baseline/) | Gradient-boosted trees on the same features | [README](classifiers/gbm_baseline/README.md) |
| [`classifiers/knn_baseline/`](classifiers/knn_baseline/) | k-nearest-neighbours monitor | [README](classifiers/knn_baseline/README.md) |
| [`classifiers/laya_finetuning/`](classifiers/laya_finetuning/) | Fine-tunes the Laya monitor (GPU) | [README](classifiers/laya_finetuning/README.md) |
| [`recovery/`](recovery/) | Recovery classifiers, rollback rules, rollback, and a results interpreter | [README](recovery/README.md) |
| [`recovery/state_db/`](recovery/state_db/) | SQLite record of every step's internal and external state | [README](recovery/state_db/README.md) |
| [`recovery/mcp_hardening/`](recovery/mcp_hardening/) | Per-call request/response signing and turn-level telemetry | [README](recovery/mcp_hardening/README.md) |

Data flows: simulator → `experiments/training_runs/<run>/` → merged by `mlp_baseline` → split by `sim/testing` →
each model's own training command → one shared scorer → `experiments/classifier_eval/<config>/`.

## Setup

Use an **arm64** Python 3.12 (torch has no Intel-Mac builds past 2.2). From the repository root:

```bash
python3.12 -m venv classifiers/mlp_baseline/.venv     # also runs logreg, gbm, knn and the tester
classifiers/mlp_baseline/.venv/bin/pip install -e "classifiers/mlp_baseline[dev]" -r sim/testing/requirements.txt

python3.12 -m venv sim/agent_env/.venv
sim/agent_env/.venv/bin/pip install -e recovery/mcp_hardening -e recovery/state_db -e classifiers/mlp_baseline \
  -e recovery -e "sim/agent_env[dev]"

python3.12 -m venv recovery/.venv
recovery/.venv/bin/pip install -e classifiers/mlp_baseline -e recovery/state_db -e "recovery[dev]"

python3.12 -m venv recovery/state_db/.venv && recovery/state_db/.venv/bin/pip install -e "recovery/state_db[dev]"
```

Laya has its own venv and a GPU setup: see [its README](classifiers/laya_finetuning/README.md).
For the hosted LLM, copy `sim/agent_env/.env.example` to `.env` ([backends](sim/agent_env/README.md#model-backends)).

## Run each part

```bash
# 1. Generate data (agent + attacks); flags and backends: sim/agent_env/README.md
cd sim/agent_env && .venv/bin/discovery-sim run --llm-backend triton --task-set hard --episodes 50 --out ../../experiments/training_runs/my-run

# 2. Score the monitors over many splits (from the repo root); results -> experiments/classifier_eval/<name>/
classifiers/mlp_baseline/.venv/bin/python sim/testing/sweep.py run --config sim/testing/configs/test1-holdout.json --model all
classifiers/mlp_baseline/.venv/bin/python sim/testing/sweep.py summarize --config sim/testing/configs/test1-holdout.json
```

**3. Recovery in the loop** (classifiers vote on each call, flagged calls are rolled back): the full
commands and how to read the results are in [`recovery/COMMANDS.md`](recovery/COMMANDS.md).
Each experiment's exact reproduce command is in its README under `experiments/`.

## Tests

```bash
M=classifiers/mlp_baseline/.venv/bin/python
(cd sim/agent_env && .venv/bin/python -m pytest -q)
$M -m pytest -q --import-mode=importlib classifiers/mlp_baseline/tests classifiers/logreg_baseline/tests \
  classifiers/gbm_baseline/tests classifiers/knn_baseline/tests sim/testing/tests   # importlib: two folders have a test_injection.py
(cd recovery && .venv/bin/python -m pytest -q)
(cd recovery/state_db && .venv/bin/python -m pytest -q)
(cd recovery/mcp_hardening && ../../sim/agent_env/.venv/bin/python -m pytest -q)
classifiers/laya_finetuning/.venv/bin/python -m pytest -q classifiers/laya_finetuning/tests   # offline, tiny model
```

## Notes

- The data is small (few request groups, few agent-error rows), so single splits swing a lot. Report
  the tester's medians, not one split.
- Superseded experiments are kept in [`archive/`](archive/README.md), each with what replaced it.

## Data and licenses

The banking data is generated by our simulator (`experiments/`). The injection detector is
trained on public datasets: Agentic Prompt-Injection 5K (CC BY 4.0) and the AgentGuard benchmark
(Apache 2.0), with ToolFault-Bench (CC BY 4.0) used only for evaluation. Attribution, pinned
revisions and license texts are in [`classifiers/mlp_baseline/sources/`](classifiers/mlp_baseline/sources/NOTICE.md).
