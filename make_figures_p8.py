"""Figures from results/*.csv: forest plot of false-referral risk differences, referral composition."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent; RES = HERE / "results"; FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
INK, MUTED, BLUE = "#222222", "#777777", "#2a78d6"

# ---------------- forest plot
D = pd.read_csv(RES / "primary_main.csv")
for c_ in ["rate", "rate_lo", "rate_hi", "rd"]: D[c_] = 100 * D[c_]  # percent / percentage points
ref = D.iloc[0]; G = D.iloc[1:].copy()
anyr = G[G.group == "Any co-pathology"]; G = G[G.group != "Any co-pathology"].sort_values("rate")
G = pd.concat([anyr, G])  # pooled row at the bottom
fig, ax = plt.subplots(figsize=(3.45, 2.85))
y = list(range(len(G)))
for i, (_, r) in enumerate(G.iterrows()):
    pooled = r.group == "Any co-pathology"
    ax.plot([r.rate_lo, r.rate_hi], [i, i], color=INK if pooled else BLUE, lw=1.4)
    ax.plot(r.rate, i, marker="D" if pooled else "o", ms=4.2 if pooled else 3.8, color=INK if pooled else BLUE,
            mec="white", mew=0.6, zorder=3)
    ax.text(1.035, i, f"{r.eyes:.0f}", va="center", ha="left", fontsize=6.5, color=MUTED, transform=ax.get_yaxis_transform())
    ax.text(1.23, i, f"{r.rd:+.0f}", va="center", ha="left", fontsize=6.5, color=INK, transform=ax.get_yaxis_transform())
ax.axvspan(ref.rate_lo, ref.rate_hi, color="#bbbbbb", alpha=0.45, lw=0)
ax.axvline(ref.rate, color=MUTED, lw=0.8, ls="--")
ax.text(ref.rate + 1.2, len(G) - 0.35, f"normal fundus\n{ref.rate:.0f}% (n={ref.eyes:.0f})", fontsize=6, color=MUTED, va="top")
ax.axhline(0.5, color="#cccccc", lw=0.5)
ax.set_yticks(y); ax.set_yticklabels(G.group.str.replace(" (incl. suspected)", " or suspect", regex=False).str.replace("fibres", "fibers", regex=False), fontsize=6.8)
ax.get_yticklabels()[0].set_fontweight("bold")
ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(G) - 0.4)
ax.set_xlabel("False DR-referral rate in DR-free eyes, % (95% CI)")
ax.text(1.035, len(G) - 0.2, "eyes", fontsize=6.5, color=MUTED, transform=ax.get_yaxis_transform(), va="bottom")
ax.text(1.23, len(G) - 0.2, "RD, pp", fontsize=6.5, color=INK, transform=ax.get_yaxis_transform(), va="bottom")
ax.grid(axis="x", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
fig.subplots_adjust(left=0.41, right=0.76, top=0.93, bottom=0.14)
fig.savefig(FIG / "fig_forest.pdf"); fig.savefig(FIG / "fig_forest.png", dpi=200); plt.close(fig)

# ---------------- referral composition per 1,000 attendees
BL = pd.read_csv(RES / "baselines.csv")
BL = BL[~BL.policy.str.startswith("Refer nobody")].iloc[::-1]
CATS = ["Referable DR", "Mild DR only", "DR, stage not recorded", "No DR keyword, other disease", "No DR keyword, no disease"]
LAB = ["Referable DR", "Mild DR only", "DR, stage unknown", "No DR keyword, other disease", "No DR keyword, no disease"]
COL = ["#2a78d6", "#6250d6", "#eda100", "#1baf7a", "#eb6834"]
NAMES = {"DR grader": "DR grader", "Age-only": "Age rule", "Oracle": "Any-keyword\noracle"}
fig, ax = plt.subplots(figsize=(3.45, 1.75))
for i, (_, r) in enumerate(BL.iterrows()):
    left = 0
    for c, col in zip(CATS, COL):
        w = r[c]
        ax.barh(i, w, left=left, color=col, height=0.6, edgecolor="white", linewidth=1.0)
        if w >= 45: ax.text(left + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=6.3, color="white" if col in ("#2a78d6", "#6250d6") else INK)
        left += w
    ax.text(left + 8, i, f"{left:.0f}", va="center", fontsize=6.5, color=INK)
lab = [next(v for k, v in NAMES.items() if r.policy.startswith(k)) for _, r in BL.iterrows()]
ax.set_yticks(range(len(BL))); ax.set_yticklabels(lab, fontsize=6.8); ax.set_ylim(-0.5, len(BL) - 0.5)
ax.set_xlim(0, 760); ax.set_xlabel("Patients referred per 1,000 attendees")
ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in COL], LAB, ncol=3, fontsize=5.4, frameon=False,
          loc="lower left", bbox_to_anchor=(-0.29, 1.0), handlelength=0.9, columnspacing=0.5, handletextpad=0.3)
fig.subplots_adjust(left=0.23, right=0.97, top=0.76, bottom=0.22)
fig.savefig(FIG / "fig_composition.pdf"); fig.savefig(FIG / "fig_composition.png", dpi=200); plt.close(fig)
print("figures written")

# ---------------- age gradient (DR-free eyes)
AG = pd.read_csv(RES / "age_gradient.csv")
fig, ax = plt.subplots(figsize=(3.45, 1.75))
for (grp, sub), col, lab, dx in zip(AG.groupby("group", sort=False), [MUTED, BLUE],
                                     ["Normal fundus", "Any co-pathology"], [-0.06, 0.06]):
    x = [i + dx for i in range(len(sub))]
    ax.errorbar(x, sub.rate, yerr=[sub.rate - sub.lo, sub.hi - sub.rate], color=col, lw=1.6, marker="o", ms=4,
                mec="white", mew=0.6, capsize=0, elinewidth=1.2)
    ax.text(len(sub) - 1 + 0.18, sub.rate.iloc[-1], lab, color=INK, fontsize=6.5, va="center")
    for xi, (_, r) in zip(x, sub.iterrows()):
        ax.text(xi, r.hi + 0.025, f"{r.eyes:.0f}", ha="center", va="bottom", fontsize=5.6, color=MUTED)
ax.set_xticks(range(4)); ax.set_xticklabels(["<50", "50–59", "60–69", "≥70"])
ax.set_xlabel("Age band (years); numbers = eyes"); ax.set_ylabel("False-referral rate")
ax.set_ylim(0, 0.68); ax.set_xlim(-0.35, 4.6)
ax.grid(axis="y", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
fig.subplots_adjust(left=0.14, right=0.98, top=0.97, bottom=0.22)
fig.savefig(FIG / "fig_age.pdf"); fig.savefig(FIG / "fig_age.png", dpi=200); plt.close(fig)
print("age figure written")
