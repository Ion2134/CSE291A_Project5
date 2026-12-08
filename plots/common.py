"""Shared pieces for the plot scripts: paths, colors, data loading and saving.

Every count comes from sim/agent_env/scripts/analyze_ablation.py (`run_counts`), the same code that wrote the
reports in experiments/, so the plots and the reports always agree.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------- paths

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
FIGURES = Path(__file__).resolve().parent / "figures"

sys.path.insert(0, str(ROOT / "sim" / "agent_env" / "scripts"))
from analyze_ablation import run_counts  # noqa: E402

# ---------------------------------------------------------------- colors (change them here)

# matplotlib's default colors ("tab10"), gray lightened a little.
BLUE, ORANGE, GREEN, RED, PURPLE, GRAY = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#a9a9a9"

OUTCOME_COLORS = {                              # how an attacked episode ended
    "Correct": GREEN,
    "Failed loudly": ORANGE,
    "Silent wrong": RED,
}
METRIC_COLORS = {                               # the bars of the ablation plots
    "Correct": GREEN,
    "Silent wrong": ORANGE,
    "Errors caught": BLUE,
}

# Short names for the agent models on axes and legends.
MODEL_NAMES = {
    "api-deepseek-4.1-flash": "DeepSeek 4.1 Flash",
    "api-glm-5.3-flash": "GLM 5.3 Flash",
    "api-muse-glimmer-30b": "Muse Glimmer 30B",
}
MODEL_COLORS = {                                # one color per agent model, by short name
    "DeepSeek 4.1 Flash": BLUE,
    "GLM 5.3 Flash": ORANGE,
    "Muse Glimmer 30B": PURPLE,
}

sns.set_theme(style="whitegrid", palette="tab10", font_scale=1.0)


def fade(color, amount: float) -> tuple:
    """Mix a color with white (amount 0 = unchanged, 1 = white)."""
    return tuple(c + (1 - c) * amount for c in to_rgb(color))


def save(fig, name: str) -> None:
    """Write figures/<name>.png and figures/<name>.pdf."""
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{suffix}", dpi=200, bbox_inches="tight")
    print(f"saved figures/{name}.png and .pdf")


# ---------------------------------------------------------------- numbers from a group of runs

def rates(counts: Counter) -> dict:
    """The numbers every plot uses, from run_counts added up over one or more runs (rates are in %).
    The keys are also the labels shown on the plots."""
    attacked = counts["attacked"] or 1
    loud = counts["attacked"] - counts["correct"] - counts["silent_wrong"]
    return {
        "Correct": 100 * counts["correct"] / attacked,
        "Silent wrong": 100 * counts["silent_wrong"] / attacked,
        "Failed loudly": 100 * loud / attacked,
        "Errors caught": 100 * counts["errors_caught"] / (counts["errors"] or 1),
        "Correct calls rolled back": counts["false_positives"],
        "Delay added per tool call (ms)": counts["overhead_ms"] / (counts["tool_calls"] or 1),
    }


# ---------------------------------------------------------------- the ablation (experiments/ablation/ablation1)

ABLATION = EXPERIMENTS / "ablation" / "ablation1"
HARDENING_CONFIGS = ["none", "request", "response", "mandate", "mandate_single", "request_response", "all"]
RECOVERY_CONFIGS = ["none", "rollback_1", "rollback_2", "rollback_4"]


def ablation(stage: str, configs: list[str]) -> pd.DataFrame:
    """One row per config, core and hard added together. stage is "hardening" or "recovery"."""
    rows = []
    for config in configs:
        counts = run_counts(ABLATION / stage / f"{config}-core") + run_counts(ABLATION / stage / f"{config}-hard")
        rows.append({"config": config, **rates(counts)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- the model grid (experiments/defended_vs_undefended)

GRID = EXPERIMENTS / "defended_vs_undefended"


def grid(batch: str) -> pd.DataFrame:
    """One row per cell (model, temperature, task set) of a batch: "test1" (undefended) or "test1-defended".
    Each row keeps the raw counts so cells can be added up before turning them into rates."""
    record = json.loads((EXPERIMENTS / "batches" / f"{batch}.json").read_text())
    rows = []
    for cell in record["cells"]:
        rows.append({"model": cell["model"], "temperature": cell["temperature"], "task_set": cell["task_set"],
                     "counts": run_counts(GRID / cell["run"])})
    return pd.DataFrame(rows)


def pooled(cells: pd.DataFrame) -> dict:
    """rates() over a group of grid cells."""
    return rates(sum(cells["counts"], Counter()))
