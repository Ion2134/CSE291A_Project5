"""Recovery sub-ablation: classifier-driven rollback with a cap of 1, 2 or 4 per episode, hardening off.

Top: correct, silent wrong and errors caught (%) per config, core and hard added together.
Bottom: correct calls rolled back by mistake (false positives).

Data: experiments/ablation/ablation1/recovery/
"""
import matplotlib.pyplot as plt
import seaborn as sns

from common import GRAY, METRIC_COLORS, RECOVERY_CONFIGS, ablation, save

df = ablation("recovery", RECOVERY_CONFIGS)
long = df.melt(id_vars="config", value_vars=list(METRIC_COLORS), var_name="metric", value_name="percent")

fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

# Top: one group of bars per config.
sns.barplot(data=long, x="config", y="percent", hue="metric", palette=METRIC_COLORS, saturation=1, ax=top)
top.set(ylabel="Rate (%)", xlabel="", ylim=(0, 100), title="Recovery Sub-Ablation")
top.legend(title="", loc="upper left")

# Bottom: the cost of recovery, correct calls it undid.
sns.barplot(data=df, x="config", y="Correct calls rolled back", color=GRAY, saturation=1, ax=bottom)
bottom.set(xlabel="Recovery configuration", ylabel="Correct calls\nrolled back")

save(fig, "ablation_recovery")
