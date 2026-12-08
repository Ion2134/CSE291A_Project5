"""How attacked episodes ended, undefended vs with every defense on, per model and overall.

Each bar adds up to 100%: correct / failed loudly (didn't finish, but the failure was visible) / silent wrong
(looked finished but was wrong). Seaborn has no stacked bars, so this one uses pandas' plot on the seaborn style.

Data: experiments/defended_vs_undefended/ (batches test1 and test1-defended)
"""
import matplotlib.pyplot as plt
import pandas as pd

from common import MODEL_NAMES, OUTCOME_COLORS, grid, pooled, save

BATCHES = {"test1": "Undefended", "test1-defended": "Defended"}
cells = {batch: grid(batch) for batch in BATCHES}

# One row per (model, batch), plus the overall pair at the bottom.
rows = {}
for model, name in [*MODEL_NAMES.items(), (None, "All models")]:
    for batch, state in BATCHES.items():
        group = cells[batch] if model is None else cells[batch][cells[batch]["model"] == model]
        rows[f"{name} ({state.lower()})"] = pooled(group)
df = pd.DataFrame(rows).T[list(OUTCOME_COLORS)].iloc[::-1]   # reversed so the first row is on top

fig, ax = plt.subplots(figsize=(9, 5))
df.plot.barh(stacked=True, color=OUTCOME_COLORS, width=0.8, ax=ax)
ax.set(xlim=(0, 100), xlabel="Attacked episodes (%)", title="Outcomes of Attacked Episodes")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
save(fig, "outcomes")
