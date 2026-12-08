"""Hardening sub-ablation: each MCP hardening config with recovery off.

Top: correct, silent wrong and errors caught (%) per config, core and hard added together.
Bottom: the time each config adds per tool call.

Data: experiments/ablation/ablation1/hardening/
"""
import matplotlib.pyplot as plt
import seaborn as sns

from common import GRAY, HARDENING_CONFIGS, METRIC_COLORS, ablation, save

df = ablation("hardening", HARDENING_CONFIGS)
long = df.melt(id_vars="config", value_vars=list(METRIC_COLORS), var_name="metric", value_name="percent")

fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

# Top: one group of bars per config.
sns.barplot(data=long, x="config", y="percent", hue="metric", palette=METRIC_COLORS, saturation=1, ax=top)
top.set(ylabel="Rate (%)", xlabel="", ylim=(0, 100), title="Hardening Sub-Ablation")
top.legend(title="", loc="upper left")

# Bottom: added time.
sns.barplot(data=df, x="config", y="Delay added per tool call (ms)", color=GRAY, saturation=1, ax=bottom)
bottom.set(xlabel="Hardening configuration", ylabel="Delay added\nper call (ms)")
bottom.tick_params(axis="x", rotation=15)

save(fig, "ablation_hardening")
