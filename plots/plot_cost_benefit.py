"""Cost vs benefit of each defense config.

x = time the defense adds per tool call (ms, log scale); y = how much it lowers the silent-wrong rate
(percentage points) against the same setup with no defense. Top left is best.

Points: every ablation config (DeepSeek 4.1 Flash, t=0.7) against its "none" row, and the full defended grid
(DeepSeek cells only, so the agent matches) against the undefended grid.

Data: experiments/ablation/ablation1/ and experiments/defended_vs_undefended/
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import ScalarFormatter

from common import BLUE, GREEN, HARDENING_CONFIGS, ORANGE, RECOVERY_CONFIGS, ablation, grid, pooled, save

DEEPSEEK = "api-deepseek-4.1-flash"
COLORS = {"Hardening": BLUE, "Recovery": ORANGE, "All defenses": GREEN}
MARKERS = {"Hardening": "o", "Recovery": "s", "All defenses": "D"}

# One row per config: its family, added ms / call, and silent-wrong drop.
rows = []
for family, configs in (("hardening", HARDENING_CONFIGS), ("recovery", RECOVERY_CONFIGS)):
    df = ablation(family, configs).set_index("config")
    family = family.capitalize()   # "Hardening" / "Recovery" in the legend
    for config in configs[1:]:   # skip "none", the baseline
        rows.append({"label": config, "family": family, "ms": df.loc[config, "Delay added per tool call (ms)"],
                     "drop": df.loc["none", "Silent wrong"] - df.loc[config, "Silent wrong"]})

before, after = grid("test1"), grid("test1-defended")
undefended = pooled(before[before["model"] == DEEPSEEK])
defended = pooled(after[after["model"] == DEEPSEEK])
rows.append({"label": "All defenses", "family": "All defenses", "ms": defended["Delay added per tool call (ms)"],
             "drop": undefended["Silent wrong"] - defended["Silent wrong"]})
points = pd.DataFrame(rows)

fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=points, x="ms", y="drop", hue="family", style="family", palette=COLORS, markers=MARKERS, s=110, ax=ax)
for _, row in points.iterrows():
    ax.annotate(row["label"], (row["ms"], row["drop"]), textcoords="offset points", xytext=(7, 3), fontsize=8)

ax.set_xscale("log")
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.set(xlabel="Delay added per tool call (ms)", ylabel="Reduction in silent-wrong rate (pp)",
       title="Cost and Benefit of Each Defense")
ax.legend(title="", loc="upper left")
save(fig, "cost_benefit")
