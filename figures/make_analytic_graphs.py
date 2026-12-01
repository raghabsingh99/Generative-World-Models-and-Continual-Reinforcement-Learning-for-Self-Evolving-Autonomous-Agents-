import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({
    "font.family": "Liberation Serif", "mathtext.fontset": "stix", "font.size": 9,
    "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.frameon": False,
    "axes.spines.top": True, "axes.spines.right": True,
})
STY = [dict(color="black", ls="-", marker="o"), dict(color="#555555", ls="--", marker="s"),
       dict(color="#999999", ls="-.", marker="^")]


def finish(ax, fn):
    ax.tick_params(top=True, right=True)
    ax.figure.savefig(fn, bbox_inches="tight", facecolor="white", dpi=300)
    plt.close(ax.figure)


# Graph A: compounding prediction error vs imagination horizon
H = np.arange(1, 31)
fig, ax = plt.subplots(figsize=(4.3, 2.7))
for (L, lab), st in zip([(1.05, "$L = 1.05$"), (1.00, "$L = 1.00$"), (0.95, "$L = 0.95$")], STY):
    err = np.array([np.sum(L ** np.arange(h)) for h in H])
    ax.plot(H, err, lw=1, ms=3, markevery=[4, 14, 29], label=lab, **st)
for h in (5, 15, 30):
    ax.axvline(h, color="#bbbbbb", lw=0.6, ls=":", zorder=0)
ax.set_xlabel("Imagination horizon $H$ (steps)")
ax.set_ylabel(r"Error bound $/\ \epsilon$")
ax.set_xlim(0, 31); ax.set_ylim(0, 70)
ax.legend(loc="upper left", fontsize=8)
finish(ax, "g_horizon.png")

# Graph B: false-alarm probability of the novelty rule vs window count m
m = np.arange(1, 9)
fig, ax = plt.subplots(figsize=(4.3, 2.7))
for (p, lab), st in zip([(0.20, "$p = 0.20$"), (0.10, "$p = 0.10$"), (0.05, "$p = 0.05$")], STY):
    ax.semilogy(m, p ** m, lw=1, ms=3.5, label=lab, **st)
ax.set_xlabel("Consecutive windows required, $m$")
ax.set_ylabel("False context-shift probability")
ax.set_xticks(m); ax.set_ylim(1e-11, 1)
ax.legend(loc="lower left", fontsize=8)
finish(ax, "g_novelty.png")

# Graph C: 95% CI half-width vs number of seeds
n = np.arange(3, 21)
hw = stats.t.ppf(0.975, n - 1) / np.sqrt(n)
fig, ax = plt.subplots(figsize=(4.3, 2.7))
ax.plot(n, hw, color="black", lw=1, marker="o", ms=3)
i10 = list(n).index(10)
ax.plot(10, hw[i10], marker="o", ms=6, mfc="white", mec="black", mew=1)
ax.annotate(f"10 seeds: {hw[i10]:.2f}$\\sigma$", xy=(10, hw[i10]), xytext=(12, 1.0), fontsize=8,
            arrowprops=dict(arrowstyle="-", lw=0.6, color="black"))
ax.set_xlabel("Independent training seeds, $n$")
ax.set_ylabel(r"95% CI half-width ($\times\,\sigma$)")
ax.set_xlim(2, 21); ax.set_ylim(0, 2.6)
ax.set_xticks([3, 5, 10, 15, 20])
finish(ax, "g_seeds.png")
print(dict(zip(n, hw.round(3))))
