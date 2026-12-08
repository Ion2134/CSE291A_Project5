"""How attacked episodes ended, undefended vs with every defense on, per model and overall.

Each model gets two bars: defended (solid, top) and undefended (faded, bottom). Each bar adds up to 100%:
correct / failed loudly (didn't finish, but the failure was visible) / silent wrong (looked finished but was wrong).

Data: experiments/defended_vs_undefended/ (batches test1 and test1-defended)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from common import GRAY, MODEL_NAMES, OUTCOME_COLORS, fade, grid, pooled, save

BATCHES = {"test1-defended": ("Defended", 0.0),   # batch: (legend label, how much to fade toward white)
           "test1": ("Undefended", 0.55)}          # listed in bar order, top to bottom
BAR_HEIGHT = 0.4

# One row per model, plus "All models" at the bottom; one column block per batch.
names = [*MODEL_NAMES.values(), "All models"]
y = np.arange(len(names))

fig, ax = plt.subplots(figsize=(9, 5))
for i, (batch, (label, amount)) in enumerate(BATCHES.items()):
    cells = grid(batch)
    groups = [cells[cells["model"] == model] for model in MODEL_NAMES] + [cells]
    df = pd.DataFrame([pooled(group) for group in groups])[list(OUTCOME_COLORS)]
    pos = y - BAR_HEIGHT / 2 + i * BAR_HEIGHT
    left = np.zeros(len(names))
    for outcome, color in OUTCOME_COLORS.items():   # stack the outcomes left to right
        ax.barh(pos, df[outcome], left=left, height=BAR_HEIGHT, color=fade(color, amount))
        left += df[outcome].values

ax.set_yticks(y, names)
ax.invert_yaxis()   # first model on top
ax.set(xlim=(0, 100), xlabel="Attacked episodes (%)", title="Outcomes of Attacked Episodes")
handles = [Patch(color=color, label=outcome) for outcome, color in OUTCOME_COLORS.items()]
handles += [Patch(color=fade(GRAY, amount), label=label) for label, amount in BATCHES.values()]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5)
save(fig, "outcomes")
