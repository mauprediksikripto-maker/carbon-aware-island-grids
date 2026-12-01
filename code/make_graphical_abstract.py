"""Graphical abstract: consequential saving of ACI- and MEF-following schedulers at s = 2% under the planner,
the independent unit-commitment model and the real GPU trace. Reads results/checks/. Writes results/figures_manuscript/."""
import os
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
CK = os.path.join(ROOT, "results", "checks"); OUT = os.path.join(ROOT, "results", "figures_manuscript")
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})

def savings(d, keep):
    a = d[d.policy == "agnostic"][["grid", "seed", "share", "dE_uc", "dE_planner"]].rename(columns={"dE_uc": "a_uc", "dE_planner": "a_pl"})
    x = d[d.policy.isin(["ACI", "MEF"]) & keep(d)].merge(a, on=["grid", "seed", "share"])
    x["uc"] = 100 * (x.a_uc - x.dE_uc) / x.a_uc; x["pl"] = 100 * (x.a_pl - x.dE_planner) / x.a_pl
    return x[x.share == 0.02].groupby(["grid", "policy"])[["uc", "pl"]].mean()
uc = savings(pd.read_csv(os.path.join(CK, "uc_rows.csv")), lambda d: d.policy == d.policy)
ac = savings(pd.read_csv(os.path.join(CK, "acme_rows.csv")), lambda d: d.slackset == "base")
cases = [("Planner model\n(synthetic jobs)", uc, "pl"), ("Unit commitment\n(synthetic jobs)", uc, "uc"), ("Unit commitment\n(real GPU trace)", ac, "uc")]

fig = plt.figure(figsize=(8.85, 3.54), dpi=300)
ax0 = fig.add_axes([0, 0, 0.36, 1]); ax0.axis("off"); ax0.set_xlim(0, 1); ax0.set_ylim(0, 1)
def box(y, h, title, body, fc):
    ax0.add_patch(FancyBboxPatch((0.04, y), 0.92, h, boxstyle="round,pad=0,rounding_size=0.03", fc=fc, ec="#4a4a4a", lw=0.8))
    ax0.text(0.5, y + h - 0.07, title, ha="center", va="center", fontsize=8.2, fontweight="bold")
    ax0.text(0.5, y + h - 0.135, body, ha="center", va="top", fontsize=7, linespacing=1.3)
box(0.70, 0.27, "Which signal should data center\nschedulers follow on coal grids?", "\nAverage intensity (ACI) or marginal\nemission factor (MEF)?", "#dce9f7")
box(0.365, 0.27, "Open merit-order model", "Jawa-Bali and Sumatera, official 2024 data\ncoal minimum, take-or-pay gas, curtailment\nschedules scored by re-dispatching the grid", "#dce9f7")
box(0.03, 0.27, "Checks fixed in advance", "independent unit commitment\n450,590 real GPU jobs, capacity limit", "#f9e6d2")
for y0, y1 in [(0.70, 0.635), (0.365, 0.30)]:
    ax0.annotate("", (0.5, y1 + 0.005), (0.5, y0 - 0.005), arrowprops=dict(arrowstyle="-|>", color="#4a4a4a", lw=1.0))
ax = fig.add_axes([0.44, 0.17, 0.54, 0.68])
x = np.arange(3); w = 0.19
cols = {("Jawa_Bali", "ACI"): "#f2b49a", ("Jawa_Bali", "MEF"): "#D55E00", ("Sumatera", "ACI"): "#9cc8e8", ("Sumatera", "MEF"): "#0072B2"}
offs = {("Jawa_Bali", "ACI"): -1.5, ("Jawa_Bali", "MEF"): -0.5, ("Sumatera", "ACI"): 0.5, ("Sumatera", "MEF"): 1.5}
for (g, pol), o in offs.items():
    v = [t.loc[(g, pol), col] for _, t, col in cases]
    ax.bar(x + o * w, v, w, color=cols[(g, pol)], label=f"{'Jawa-Bali' if g == 'Jawa_Bali' else 'Sumatera'}, {pol}")
    for xi, vi in zip(x + o * w, v):
        ax.text(xi, vi + (0.3 if vi >= 0 else -0.3), f"{vi:.1f}", ha="center", va="bottom" if vi >= 0 else "top", fontsize=5.8)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x, [c[0] for c in cases], fontsize=7); ax.tick_params(axis="y", labelsize=7)
ax.set_ylabel("Emission saving vs carbon-agnostic (%)", fontsize=7)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.set_ylim(-4, 13.5)
ax.legend(ncol=4, fontsize=6.3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.2, columnspacing=0.9)
fig.text(0.71, 0.015, "Flexible load = 2% of mean demand. MEF never raised emissions; ACI raised them on Sumatera\nand saved little or nothing on Jawa-Bali.", ha="center", fontsize=6.6, style="italic")
fig.savefig(os.path.join(OUT, "Graphical_abstract.pdf")); fig.savefig(os.path.join(OUT, "Graphical_abstract.png"), dpi=300)
print("written")
