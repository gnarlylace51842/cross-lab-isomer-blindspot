"""
Paper figure set. Okabe-Ito CVD-safe palette; same-lab=blue, cross-lab=vermillion.
Every series is also direct-labelled so identity is never color-alone.
Outputs 300-dpi PNGs to results/figures/.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

from floors_and_gap import clean_subset, per_compound_floors, dist

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(RESULTS, "figures")
os.makedirs(FIG, exist_ok=True)

SAME = "#0072B2"   # same-lab (optimistic) floor
CROSS = "#D55E00"  # cross-lab (honest) floor
INK = "#222222"
MUTED = "#666666"
GRID = "#DDDDDD"
TAU_SL, TAU_XL = 0.109, 0.252

mpl.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300, "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)


def fig1_floor_gap(wl_all, xl_all, sl, xl):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 4.0))
    # A: pooled distance distributions
    bins = np.linspace(0, 1, 41)
    a.hist(wl_all, bins=bins, density=True, color=SAME, alpha=0.55, label="same-lab")
    a.hist(xl_all, bins=bins, density=True, color=CROSS, alpha=0.55, label="cross-lab")
    a.axvline(TAU_SL, color=SAME, ls="--", lw=1.5)
    a.axvline(TAU_XL, color=CROSS, ls="--", lw=1.5)
    a.text(TAU_SL, a.get_ylim()[1]*0.92, f" floor {TAU_SL}", color=SAME, fontsize=8)
    a.text(TAU_XL, a.get_ylim()[1]*0.80, f" floor {TAU_XL}", color=CROSS, fontsize=8)
    a.set_xlabel("spectral distance (1 - entropy similarity)")
    a.set_ylabel("density"); a.set_title("A  Replicate-distance distributions")
    a.legend(frameon=False, fontsize=9); style(a)
    # B: paired per-compound scatter
    b.scatter(sl, xl, s=10, color=MUTED, alpha=0.45, edgecolor="none")
    lim = 0.9
    b.plot([0, lim], [0, lim], color=INK, lw=1, ls="-")
    b.set_xlim(0, lim); b.set_ylim(0, lim)
    frac = 100*np.mean(xl > sl)
    b.text(0.05, 0.86, f"{frac:.0f}% of compounds above y=x\n(more variable across labs)\nWilcoxon p ≈ 3×10$^{{-39}}$",
           fontsize=8.5, color=INK, va="top")
    b.set_xlabel("same-lab distance (per compound)")
    b.set_ylabel("cross-lab distance (per compound)")
    b.set_title("B  The same molecule, within vs across labs"); style(b)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_floor_gap.png")); plt.close(fig)


def fig2_census(census):
    scopes = ["all", "one_drug", "both_drug"]
    labels = ["All pairs\n(n=3,245)", "≥1 drug\n(n=556)", "Both drugs\n(n=98)"]
    within = [census.loc[census.scope == s, "within_lab"].iloc[0]*100 for s in scopes]
    cross = [census.loc[census.scope == s, "cross_lab"].iloc[0]*100 for s in scopes]
    x = np.arange(len(scopes)); w = 0.36
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    b1 = ax.bar(x - w/2, within, w, color=SAME, label="same-lab floor")
    b2 = ax.bar(x + w/2, cross, w, color=CROSS, label="cross-lab floor")
    for rects in (b1, b2):
        for r in rects:
            ax.text(r.get_x()+r.get_width()/2, r.get_height()+0.3,
                    f"{r.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("% of isomer pairs indistinguishable")
    ax.set_title("Isomer pairs unresolvable by MS/MS:\nthe replicate floor you choose changes the answer")
    ax.legend(frameon=False, fontsize=9, loc="upper right"); style(ax)
    ax.set_ylim(0, max(cross)*1.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_census.png")); plt.close(fig)


def fig3_atlas(obs):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 4.0))
    # A: rate vs Tanimoto
    obs = obs.copy()
    obs["tbin"] = pd.cut(obs.tanimoto, [0, .3, .5, .7, .85, 1.01],
                         labels=["0–.3", ".3–.5", ".5–.7", ".7–.85", ".85–1"])
    g = obs.groupby("tbin", observed=True)["indist_xlab"].agg(["mean", "count"])
    xs = np.arange(len(g))
    bars = a.bar(xs, g["mean"]*100, color=CROSS, width=0.7)
    for r, n in zip(bars, g["count"]):
        a.text(r.get_x()+r.get_width()/2, r.get_height()+0.6,
               f"{r.get_height():.0f}%", ha="center", fontsize=8.5)
        a.text(r.get_x()+r.get_width()/2, 1.0, f"n={int(n)}", ha="center", fontsize=7, color="white")
    a.set_xticks(xs); a.set_xticklabels(g.index, fontsize=8.5)
    a.set_xlabel("structural similarity of the two isomers (Tanimoto)")
    a.set_ylabel("% indistinguishable (cross-lab floor)")
    a.set_title("A  Blind spots rise with structural similarity"); style(a)
    # B: scaffold relationship
    rate_same = obs[obs.same_scaffold == True]["indist_xlab"].mean()*100
    rate_skel = obs[obs.same_scaffold == False]["indist_xlab"].mean()*100
    bars = b.bar([0, 1], [rate_same, rate_skel], color=[CROSS, SAME], width=0.6)
    for r in bars:
        b.text(r.get_x()+r.get_width()/2, r.get_height()+0.4, f"{r.get_height():.1f}%",
               ha="center", fontsize=9)
    b.set_xticks([0, 1]); b.set_xticklabels(["same scaffold\n(positional isomer)", "different scaffold\n(skeletal isomer)"], fontsize=8.5)
    b.set_ylabel("% indistinguishable (cross-lab floor)")
    b.set_title("B  Positional isomers are the blind spots"); style(b)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_atlas.png")); plt.close(fig)


def fig4_robustness():
    # from metric_robustness.py output
    data = {"entropy similarity": (5.6, 14.9), "cosine": (7.4, 14.6)}
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    x = np.arange(len(data)); w = 0.36
    within = [v[0] for v in data.values()]; cross = [v[1] for v in data.values()]
    b1 = ax.bar(x - w/2, within, w, color=SAME, label="same-lab floor")
    b2 = ax.bar(x + w/2, cross, w, color=CROSS, label="cross-lab floor")
    for rects in (b1, b2):
        for r in rects:
            ax.text(r.get_x()+r.get_width()/2, r.get_height()+0.2, f"{r.get_height():.1f}%",
                    ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(list(data.keys()))
    ax.set_ylabel("% of isomer pairs indistinguishable")
    ax.set_title("The gap survives an independent similarity metric")
    ax.legend(frameon=False, fontsize=9); style(ax); ax.set_ylim(0, 18)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_metric_robustness.png")); plt.close(fig)


def main():
    df = clean_subset()
    wl_med, xl_med, wl_all, xl_all = per_compound_floors(df)
    both = [k for k in wl_med if k in xl_med]
    sl = np.array([wl_med[k] for k in both]); xl = np.array([xl_med[k] for k in both])
    fig1_floor_gap(wl_all, xl_all, sl, xl)
    fig2_census(pd.read_csv(os.path.join(RESULTS, "gap_census_by_scope.csv")))
    fig3_atlas(pd.read_parquet(os.path.join(RESULTS, "atlas_observations.parquet")))
    fig4_robustness()
    print("wrote figures to", FIG)
    for f in sorted(os.listdir(FIG)):
        print("  ", f)


if __name__ == "__main__":
    main()
