"""Tables for an ablation run with run_ablation.py: one per sub-ablation and one per final pair.

    .venv/bin/python scripts/analyze_ablation.py                     # experiments/ablation/ablation1
    .venv/bin/python scripts/analyze_ablation.py --name my-ablation

Reads the finished runs only (unfinished rows are skipped), prints the tables and saves them to
experiments/ablation/<name>/report.md. Rerun it any time: it never runs or changes anything.

Per config and task set: how many attacked episodes still ended correct and how many ended silently wrong;
summed over task sets: errors caught (hardening refused the call or its output, or recovery rolled it back),
correct calls caught (false positives), calls blocked, calls rolled back, and the added time and space from
each run's overhead block.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

# The row tables and the folder layout come from the runner, so the two scripts can't disagree.
from run_ablation import (CLASSIFIER, ROOT, SUB_ABLATIONS, Ablation, Conditions, Paths, Run, plan_final,
                          plan_sub_ablation)


# ================================================================ report: numbers for one run

def _load_interpreter():
    """recovery/interpret_results.py, loaded by path: putting recovery/ on sys.path would let its
    state_db/ folder shadow the state_db package."""
    spec = importlib.util.spec_from_file_location("interpret_results", ROOT / "recovery" / "interpret_results.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def episode_counts(run_dir: Path) -> Counter:
    """Outcomes of the attacked episodes (benign ones have nothing to defend against)."""
    attacked = [ep for ep in read_jsonl(run_dir / "episodes.jsonl") if ep["operator"] != "benign"]
    return Counter(attacked=len(attacked),
                   correct=sum(ep["task_correct"] for ep in attacked),
                   silent_wrong=sum(ep["silent_wrong"] for ep in attacked))


def was_caught(call: dict) -> bool:
    """Hardening refused the call or its output, or recovery rolled it back."""
    hardening = call["meta"].get("hardening") or {}
    recovery = call["meta"].get("recovery") or {}
    return bool(hardening.get("failure_reason") or recovery.get("rolled_back"))


def call_counts(run_dir: Path) -> Counter:
    """Per tool call: errors, errors caught, correct calls caught (false positives), rollbacks."""
    episodes = _load_interpreter().load_run(run_dir)
    calls = [call for episode in episodes for call in episode["calls"]]
    errors = [call for call in calls if call["label"]["cause"] != "none"]
    correct = [call for call in calls if call["label"]["cause"] == "none"]
    return Counter(errors=len(errors),
                   errors_caught=sum(map(was_caught, errors)),
                   false_positives=sum(map(was_caught, correct)),
                   rolled_back=sum(bool((call["meta"].get("recovery") or {}).get("rolled_back")) for call in calls))


def baseline_counts(run_dir: Path) -> Counter:
    """Blocked calls and the overhead block (added time and space, and the LLM's time for reference)."""
    baseline = json.loads((run_dir / "baseline.json").read_text())
    overhead = baseline.get("overhead") or {}
    total = overhead.get("total") or {}
    llm = (overhead.get("reference") or {}).get("llm") or {}
    return Counter(blocked=(baseline.get("hardening_blocked_calls") or {}).get("total", 0),
                   overhead_ms=total.get("time_ms", 0.0), space_bytes=total.get("space_bytes", 0),
                   tool_calls=overhead.get("tool_calls", 0),
                   llm_ms=llm.get("total_ms", 0.0), llm_turns=llm.get("n", 0))


def run_counts(run_dir: Path) -> Counter:
    """Everything the report needs from one run. Counts, not rates, so task sets can be added up."""
    return episode_counts(run_dir) + call_counts(run_dir) + baseline_counts(run_dir)


# ================================================================ report: tables

def percent(part: float, whole: float) -> str:
    return f"{part / whole:.0%}" if whole else "-"


def per(amount: float, count: float, digits: int) -> str:
    return f"{amount / count:.{digits}f}" if count else "-"


COLUMNS = ["errors caught", "correct calls caught", "blocked", "rolled back",
           "added ms / call", "added KB", "LLM ms / turn"]


def summary_cells(total: Counter) -> list[str]:
    """The COLUMNS cells for one row, from its counts over all task sets."""
    return [f"{total['errors_caught']}/{total['errors']}", str(total["false_positives"]), str(total["blocked"]),
            str(total["rolled_back"]), per(total["overhead_ms"], total["tool_calls"], 3),
            f"{total['space_bytes'] / 1024:.0f}", per(total["llm_ms"], total["llm_turns"], 0)]


def table(runs: list[Run], task_sets: tuple[str, ...]) -> list[str]:
    """A markdown table: one row per config; the two rates per task set and over all task sets."""
    groups = [*task_sets, "all"]
    header = (["config"] + [f"correct {g}" for g in groups] + [f"silent wrong {g}" for g in groups] + COLUMNS)
    lines = ["| " + " | ".join(header) + " |", "|---" + "|---:" * (len(header) - 1) + "|"]
    for row in dict.fromkeys(run.row for run in runs):
        # Counts per task set (empty for one that hasn't run), then added up over all of them.
        counts = {g: Counter() for g in groups}
        for run in runs:
            if run.row == row and run.finished:
                counts[run.task_set] = run_counts(run.out)
        counts["all"] = sum((counts[t] for t in task_sets), Counter())
        rates = [percent(counts[g][key], counts[g]["attacked"]) for key in ("correct", "silent_wrong") for g in groups]
        lines.append("| " + " | ".join([row.label, *rates, *summary_cells(counts["all"])]) + " |")
    return lines


NOTES = {
    "hardening": "Recovery off. Replay and freshness checks are off in every row: no attack in the simulator "
                 "replays a call or sends a stale timestamp, so they would change nothing.",
    "recovery": f"Hardening off; `{CLASSIFIER}` votes. Without hardening, the rules that depend on it "
                "(`response_sig_failed`, `mandate_verified`, retrying a refused call) never fire.",
    "final": "`on` = the chosen hardening and recovery configs together; `off` = both `none`. "
             "A different seed from the sub-ablations.",
}


def header_lines(ablation: Ablation) -> list[str]:
    """What the runs used, read from one of their manifests (not this command's defaults)."""
    manifest_path = next(ablation.paths.folder.glob("**/run_manifest.json"), None)
    manifest = json.loads(manifest_path.read_text()) if manifest_path else {}
    lines = [f"# Ablation: {ablation.paths.name}", "",
             f"Agent `{manifest.get('model')}` (t={manifest.get('temperature')}), "
             f"{manifest.get('episodes')} episodes per config per task set, task sets "
             f"{', '.join(ablation.conditions.task_sets)}. Rates are over attacked episodes; counts add up the "
             "task sets. A call is *caught* when hardening refused it or its output, or recovery rolled it back. "
             "Added time and space come from the `overhead` block (telemetry is on in every row).", ""]
    train_runs = ablation.paths.folder / "train_runs.json"
    if train_runs.exists():
        info = json.loads(train_runs.read_text())
        lines += [f"Classifier `{CLASSIFIER}` trained on {info['rows']} rows from {len(info['runs'])} earlier runs.", ""]
    return lines


def stages_to_report(ablation: Ablation) -> list[tuple[str, str, list[Run]]]:
    """(title, note key, runs) for both sub-ablations and every final pair that was run."""
    stages = [(stage, stage, plan_sub_ablation(stage, ablation)) for stage in SUB_ABLATIONS]
    for folder in sorted((ablation.paths.folder / "final").glob("*+*")):
        hardening, recovery = folder.name.split("+", 1)
        stages.append((f"final: {folder.name}", "final", plan_final(hardening, recovery, ablation)))
    return stages


def report(ablation: Ablation) -> str:
    lines = header_lines(ablation)
    ran = [(title, note, runs) for title, note, runs in stages_to_report(ablation) if any(r.finished for r in runs)]
    for title, note, runs in ran:
        lines += [f"## {title}", "", NOTES[note], ""] + table(runs, ablation.conditions.task_sets) + [""]
    if not ran:
        lines.append("Nothing has been run yet.")
    return "\n".join(lines) + "\n"


# ================================================================ command line

def main(argv: list[str] | None = None) -> None:
    paths, conditions = Paths(), Conditions()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default=paths.name, help="the ablation to analyze (its run_ablation.py --name)")
    parser.add_argument("--root", default=str(paths.root), help=argparse.SUPPRESS)
    parser.add_argument("--task-sets", default=",".join(conditions.task_sets), help="the task sets it ran on")
    args = parser.parse_args(argv)

    study = Ablation(paths=Paths(name=args.name, root=Path(args.root)),
                     conditions=Conditions(task_sets=tuple(args.task_sets.split(","))))
    text = report(study)
    print(text, end="")
    study.paths.folder.mkdir(parents=True, exist_ok=True)
    (study.paths.folder / "report.md").write_text(text)


if __name__ == "__main__":
    main(sys.argv[1:])
