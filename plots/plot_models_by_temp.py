"""Each agent model across temperatures, undefended vs with every defense on, on one plot.

x = temperature, y = % of attacked episodes that ended correct (core and hard added together).
One color per model; solid line = all defenses on, dashed lighter line = undefended.

Data: experiments/defended_vs_undefended/ (batches test1 and test1-defended, same seeds per cell)
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from common import GRAY, MODEL_COLORS, MODEL_NAMES, grid, pooled, save

BATCHES = {   # batch -> (label, line style, opacity)
    "test1": ("Undefended", "--", 0.8),
    "test1-defended": ("All defenses on", "-", 1.0),
}

fig, ax = plt.subplots(figsize=(8, 5))

for batch, (label, style, alpha) in BATCHES.items():
    # One row per (model, temperature) for this batch.
    rows = []
    for (model, temperature), group in grid(batch).groupby(["model", "temperature"]):
        rows.append({"model": MODEL_NAMES[model], "temperature": temperature, "correct": pooled(group)["Correct"]})
    df = pd.DataFrame(rows)
    sns.lineplot(data=df, x="temperature", y="correct", hue="model", palette=MODEL_COLORS, linestyle=style,
                 alpha=alpha, marker="o", markersize=8, linewidth=2.5, legend=False, ax=ax)

ax.set(ylim=(0, 100), xticks=[0.2, 0.7, 1.0], xlabel="Temperature", ylabel="Attacked episodes correct (%)",
       title="Task Correctness by Model and Temperature")

# Legend: the colors are models, the line styles are defended / undefended.
handles = [Line2D([], [], color=color, linewidth=2.5, label=name) for name, color in MODEL_COLORS.items()]
handles += [Line2D([], [], color=GRAY, linestyle=style, alpha=alpha, linewidth=2.5, label=label)
            for label, style, alpha in BATCHES.values()]
ax.legend(handles=handles, loc="lower left", ncol=2)
save(fig, "models_by_temp")
