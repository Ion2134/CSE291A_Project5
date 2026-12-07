"""Compare two batches cell by cell: an undefended model grid and the same grid rerun with defenses on.

    .venv/bin/python scripts/compare_batches.py                                   # test1 vs test1-defended
    .venv/bin/python scripts/compare_batches.py --before test1 --after test1-defended

Cells are paired by model, temperature and task set (both batches must use the same seeds, so each pair
faces the same tasks and attacks). Prints one line per cell, a line per model and an overall line, and
saves them to <runs dir>/<after>-report.md. Only finished cells are compared. It never runs anything.

The counts come from analyze_ablation.run_counts, so every number means what it means in the ablation tables.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from analyze_ablation import per, percent, run_counts

AGENT_ENV = Path(__file__).resolve().parents[1]
EXPERIMENTS = AGENT_ENV.parents[1] / "experiments"   # repo-root experiments/


def cells(batches_dir: Path, name: str) -> dict[tuple, str]:
    """(model, temperature, task set) -> run name, from the batch record experiments/batches/<name>.json."""
    record = json.loads((batches_dir / f"{name}.json").read_text())
    return {(c["model"], c["temperature"], c["task_set"]): c["run"] for c in record["cells"]}


def finished(folder: Path) -> bool:
    return (folder / "baseline.json").exists() and (folder / "episodes.jsonl").exists()


HEADER = ["model", "t", "task set", "correct before", "correct after", "silent wrong before", "silent wrong after",
          "failed loudly after", "errors caught", "correct calls caught", "rolled back", "blocked",
          "added ms / call"]


def line(label: list[str], before: Counter, after: Counter) -> str:
    loud = after["attacked"] - after["correct"] - after["silent_wrong"]
    cells_ = [percent(before["correct"], before["attacked"]), percent(after["correct"], after["attacked"]),
              percent(before["silent_wrong"], before["attacked"]), percent(after["silent_wrong"], after["attacked"]),
              percent(loud, after["attacked"]), f"{after['errors_caught']}/{after['errors']}",
              str(after["false_positives"]), str(after["rolled_back"]), str(after["blocked"]),
              per(after["overhead_ms"], after["tool_calls"], 3)]
    return "| " + " | ".join([*label, *cells_]) + " |"


def report(runs_dir: Path, batches_dir: Path, before_name: str, after_name: str) -> str:
    before_cells, after_cells = cells(batches_dir, before_name), cells(batches_dir, after_name)
    rows, by_model = [], {}
    total = {"before": Counter(), "after": Counter()}
    for key in sorted(before_cells.keys() & after_cells.keys()):
        before_dir, after_dir = runs_dir / before_cells[key], runs_dir / after_cells[key]
        if not (finished(before_dir) and finished(after_dir)):
            continue
        before, after = run_counts(before_dir), run_counts(after_dir)
        model, temperature, task_set = key
        rows.append(line([model, f"{temperature:g}", task_set], before, after))
        model_total = by_model.setdefault(model, {"before": Counter(), "after": Counter()})
        for side, counts in (("before", before), ("after", after)):
            model_total[side] += counts
            total[side] += counts

    table = ["| " + " | ".join(HEADER) + " |", "|---|---:|---|" + "---:|" * (len(HEADER) - 3)]
    lines = [f"# {after_name} vs {before_name}", "",
             f"{len(rows)} of {len(before_cells)} cells finished. Each pair has the same model, temperature, task set "
             "and seed, so the same tasks and attacks. Rates are over attacked episodes; *failed loudly* = attacked "
             "episodes that ended neither correct nor silently wrong (the defense stopped the task). Per cell, 50 "
             "episodes leave about ±13 points of run-to-run noise: read the per-model and overall lines first.", "",
             "## Overall and per model", "", *table,
             *(line([f"**{model}**", "all", "all"], t["before"], t["after"]) for model, t in sorted(by_model.items())),
             line(["**all models**", "all", "all"], total["before"], total["after"]), "",
             "## Per cell", "", *table, *rows]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", default="test1", help="the undefended batch")
    parser.add_argument("--after", default="test1-defended", help="the same grid with defenses on")
    parser.add_argument("--runs-dir", default=str(EXPERIMENTS / "defended_vs_undefended"))
    parser.add_argument("--batches-dir", default=str(EXPERIMENTS / "batches"))
    args = parser.parse_args(argv)
    text = report(Path(args.runs_dir), Path(args.batches_dir), args.before, args.after)
    print(text, end="")
    (Path(args.runs_dir) / f"{args.after}-report.md").write_text(text)


if __name__ == "__main__":
    main(sys.argv[1:])
