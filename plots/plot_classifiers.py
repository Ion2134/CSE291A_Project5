"""Compare the classifiers (monitors) on the held-out test1 runs.

Left: two bars per model, cause macro-F1 (solid) and error AUROC (light).
      Bar = median over repeats, whisker = min to max of the repeats.
Right: false-alarm rate vs missed-error rate (lower left is better).
Each model keeps the same color in both panels.

Data: experiments/classifier_eval/test1-holdout/summary/ (results.csv, raw/repeats.csv)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from common import EXPERIMENTS, GRAY, save

SUMMARY = EXPERIMENTS / "classifier_eval" / "test1-holdout" / "summary"
MODELS = ["rules", "rules_plus", "knn", "mlp", "stacking", "gbm_checks", "gbm_memory",
          "logreg_checks", "logreg_memory", "laya"]   # left out: majority (a trivial baseline)
COLORS = dict(zip(MODELS, sns.color_palette("tab10")))   # one color per model
BARS = {"cause_macro_f1": ("Cause macro-F1", 0.0),   # metric: (legend label, how much to fade toward white)
        "error_auroc": ("Error AUROC", 0.55)}
BAR_HEIGHT = 0.4


def fade(color, amount):
    """Mix a color with white (amount 0 = unchanged, 1 = white)."""
    return tuple(c + (1 - c) * amount for c in to_rgb(color))

LABEL_OFFSETS = {"mlp": (5, -11), "gbm_memory": (5, -11)}   # nudge labels that overlap (points)

results = pd.read_csv(SUMMARY / "results.csv")
repeats = pd.read_csv(SUMMARY / "raw" / "repeats.csv")
median = results.pivot(index="model", columns="metric", values="median").loc[MODELS].reset_index()
median = median.sort_values("cause_macro_f1", ascending=False)   # best macro-F1 at the top

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6))

# Left: two bars per model, whisker from the worst to the best repeat.
y = np.arange(len(median))
for i, (metric, (label, amount)) in enumerate(BARS.items()):
    values = median[metric].values
    spread = repeats.groupby("model")[metric].agg(["min", "max"]).loc[median["model"]]
    low, high = (values - spread["min"].values).clip(0), (spread["max"].values - values).clip(0)   # clip: rounding
    pos = y - BAR_HEIGHT / 2 + i * BAR_HEIGHT
    left.barh(pos, values, height=BAR_HEIGHT, color=[fade(COLORS[m], amount) for m in median["model"]])
    left.errorbar(values, pos, xerr=[low, high], fmt="none", ecolor="black", elinewidth=1.2, capsize=3)
left.set_yticks(y, median["model"])
left.invert_yaxis()
left.set(xlabel="Score", ylabel="Monitor", xlim=(0, 1), title="Cause Macro-F1 and Error AUROC")
left.legend(handles=[Patch(color=fade(GRAY, amount), label=label) for label, amount in BARS.values()],
            loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)

# Right: the two ways to be wrong.
sns.scatterplot(data=median, x="false_alarm_rate", y="missed_error_rate", hue="model", palette=COLORS,
                s=90, edgecolor="black", linewidth=0.5, legend=False, ax=right)
for _, row in median.iterrows():
    right.annotate(row["model"], (row["false_alarm_rate"], row["missed_error_rate"]),
                   textcoords="offset points", xytext=LABEL_OFFSETS.get(row["model"], (5, 3)), fontsize=8)
right.set(xlabel="False alarm rate", ylabel="Missed error rate", title="False Alarms vs. Missed Errors")

save(fig, "classifiers")
