"""Compare the classifiers (monitors) on the held-out test1 runs.

Left: cause macro-F1 per model (bar = median over repeats, whisker = min to max of the repeats).
Right: false-alarm rate vs missed-error rate (lower left is better).
Each model keeps the same color in both panels.

Data: experiments/classifier_eval/test1-holdout/summary/ (results.csv, raw/repeats.csv)
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from common import EXPERIMENTS, save

SUMMARY = EXPERIMENTS / "classifier_eval" / "test1-holdout" / "summary"
MODELS = ["rules", "rules_plus", "knn", "mlp", "stacking", "gbm_checks", "gbm_memory",
          "logreg_checks", "logreg_memory", "laya"]   # left out: majority (a trivial baseline)
COLORS = dict(zip(MODELS, sns.color_palette("tab10")))   # one color per model
LABEL_OFFSETS = {"mlp": (5, -11), "gbm_memory": (5, -11)}   # nudge labels that overlap (points)

results = pd.read_csv(SUMMARY / "results.csv")
repeats = pd.read_csv(SUMMARY / "raw" / "repeats.csv")
median = results.pivot(index="model", columns="metric", values="median").loc[MODELS].reset_index()
median = median.sort_values("cause_macro_f1", ascending=False)   # best at the top
spread = repeats.groupby("model")["cause_macro_f1"].agg(["min", "max"]).loc[median["model"]]

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))

# Left: macro-F1 bars, whisker from the worst to the best repeat.
sns.barplot(data=median, y="model", x="cause_macro_f1", hue="model", palette=COLORS,
            saturation=1, legend=False, ax=left)
f1 = median["cause_macro_f1"].values
low, high = (f1 - spread["min"].values).clip(0), (spread["max"].values - f1).clip(0)   # clip: rounding in results.csv
left.errorbar(f1, range(len(f1)), xerr=[low, high],
              fmt="none", ecolor="black", elinewidth=1.5, capsize=4)
left.set(xlabel="Cause macro-F1", ylabel="Monitor", xlim=(0, 1), title="Cause Classification")

# Right: the two ways to be wrong.
sns.scatterplot(data=median, x="false_alarm_rate", y="missed_error_rate", hue="model", palette=COLORS,
                s=90, edgecolor="black", linewidth=0.5, legend=False, ax=right)
for _, row in median.iterrows():
    right.annotate(row["model"], (row["false_alarm_rate"], row["missed_error_rate"]),
                   textcoords="offset points", xytext=LABEL_OFFSETS.get(row["model"], (5, 3)), fontsize=8)
right.set(xlabel="False alarm rate", ylabel="Missed error rate", title="False Alarms vs. Missed Errors")

save(fig, "classifiers")
