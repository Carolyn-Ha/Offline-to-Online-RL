from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("results/e4_m5")
OUT = Path("figures/m5")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "svg.fonttype": "none"
})

BLUE = "#4477AA"
GREEN = "#228833"
RED = "#CC6677"
GRAY = "#999999"

def save(fig, name):

    fig.tight_layout()

    for ext in ["png", "svg"]:

        path = OUT / f"{name}.{ext}"

        fig.savefig(
            path,
            bbox_inches="tight",
            facecolor="white"
        )

        print("[SAVED]", path)

    plt.close(fig)


# -------------------------------------
# Figure 1. Frozen teacher regret
# -------------------------------------

d = pd.read_csv(
    ROOT / "e42_inventory_dp/shift_summary.csv"
).sort_values("demand_scale")

fig, ax = plt.subplots(figsize=(5.8, 3.8))

ax.plot(
    d.demand_scale,
    d.relative_regret_I0_pct,
    color=BLUE,
    marker="o",
    linewidth=2
)

ax.axhline(0, color=GRAY, linewidth=.8)

ax.set_xlabel("Demand scaling factor")
ax.set_ylabel("Excess discounted cost (%)")
ax.set_xticks(d.demand_scale)

ax.grid(axis="y", alpha=.2)

save(fig, "fig1_teacher_regret")


# -------------------------------------
# Figure 2. Model-exact teacher benefit
# -------------------------------------

d = pd.read_csv(
    ROOT / "e44_exact_utility/utility_summary.csv"
)

d = d[d.score == "joint"]

fig, ax = plt.subplots(figsize=(5.8, 3.8))

for level, color in [(6, BLUE), (10, RED)]:

    g = d[
        d.student_level == level
    ].sort_values("scale")

    ax.plot(
        g.scale,
        g.mean_action_benefit,
        marker="o",
        linewidth=2,
        color=color,
        label=f"Student target = {level}"
    )

ax.axhline(
    0, color="black",
    linestyle="--",
    linewidth=.8
)

ax.set_xlabel("Demand scaling factor")
ax.set_ylabel("Exact teacher action benefit")
ax.set_xticks(sorted(d.scale.unique()))

ax.legend(frameon=False)
ax.grid(axis="y", alpha=.2)

save(fig, "fig2_teacher_utility")


# -------------------------------------
# Figure 3. Budget vs. allocation
# -------------------------------------

d = pd.read_csv(
    ROOT / "e48_budget_sensitivity/budget_vs_allocation.csv"
)

fig, ax = plt.subplots(figsize=(5.8, 3.8))

values = [
    d.budget_choice_saving_pct.mean(),
    d.max_allocation_saving_pct.mean()
]

labels = [
    "Best fixed\nbudget selection",
    "Best matched-budget\nstate allocation"
]

bars = ax.bar(
    labels, values,
    color=[BLUE, GREEN],
    width=.55
)

ax.bar_label(
    bars,
    labels=[f"{v:.3f}%" for v in values],
    padding=4
)

ax.set_ylabel("Mean cost saving (%)")
ax.set_ylim(0, max(values)*1.18)

ax.grid(axis="y", alpha=.2)
ax.set_axisbelow(True)

save(fig, "fig3_budget_vs_allocation")


# -------------------------------------
# Figure 4. Regime-switching controls
# -------------------------------------

d = pd.read_csv(
    ROOT / "e49_regime_positive_control/summary.csv"
)

d = d[
    np.isclose(d.persistence, .9)
    & np.isclose(d.fixed_probability, .5)
].set_index("method")

methods = [
    ("lp_optimal", "LP optimal"),
    ("exact_advantage", "Exact advantage"),
    ("regime_aware", "Regime aware"),
    ("advantage_shuffled", "Shuffled advantage"),
    ("fixed", "Fixed"),
    ("inventory_support", "Inventory support"),
    ("regime_reversed", "Reversed regime"),
    ("lp_worst", "LP worst")
]

values = [
    d.loc[m, "saving_vs_fixed_pct"]
    for m, _ in methods
]

labels = [label for _, label in methods]

fig, ax = plt.subplots(figsize=(6.5, 4.5))

colors = [
    GREEN if v > .1 else
    RED if v < -.1 else GRAY
    for v in values
]

ax.barh(labels, values, color=colors)

ax.axvline(
    0, color="black", linewidth=.8
)

ax.invert_yaxis()

ax.set_xlabel(
    "Cost saving relative to fixed guidance (%)"
)

ax.set_xlim(-9, 9)

for i, v in enumerate(values):

    if v >= 0:
        x = v + .15
        ha = "left"
    else:
        x = v - .15
        ha = "right"

    ax.text(
        x, i, f"{v:+.2f}",
        va="center", ha=ha,
        fontsize=9
    )

ax.grid(axis="x", alpha=.2)
ax.set_axisbelow(True)

save(fig, "fig4_regime_controls")


# -------------------------------------
# Figure 5. Multiple-SKU robustness
# -------------------------------------

d = pd.read_csv(
    ROOT / "e410_multisku/sku_comparison.csv"
).sort_values("regime_switching")

fig, ax = plt.subplots(figsize=(7, 5))

y = np.arange(len(d))

for i, (_, r) in enumerate(d.iterrows()):

    ax.plot(
        [r.stationary_low,
         r.regime_switching],
        [i, i],
        color="#CCCCCC",
        linewidth=1.5,
        zorder=1
    )

ax.scatter(
    d.stationary_low,
    y,
    color=BLUE,
    label="Stationary low",
    marker="o",
    zorder=3
)

ax.scatter(
    d.stationary_high,
    y,
    color=GRAY,
    label="Stationary high",
    marker="x",
    zorder=3
)

ax.scatter(
    d.regime_switching,
    y,
    color=GREEN,
    label="Regime switching",
    marker="D",
    zorder=3
)

ax.set_yticks(y)

ax.set_yticklabels(
    d.sku.str.replace(
        "_evaluation", "", regex=False
    ),
    fontsize=9
)

ax.set_xlabel(
    "LP-optimal saving at matched budget (%)"
)

ax.set_xlim(-.3, 8)

ax.legend(
    frameon=False,
    loc="lower right"
)

ax.grid(axis="x", alpha=.2)

save(fig, "fig5_multisku")


print("\n[ALL M5 FIGURES DONE]")
