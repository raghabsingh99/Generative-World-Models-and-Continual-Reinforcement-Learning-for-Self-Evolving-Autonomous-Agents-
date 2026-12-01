import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

plt.rcParams.update({"font.family": "Liberation Serif", "mathtext.fontset": "stix", "font.size": 9})
K = "black"
GREY = "#f0f0f0"


def box(ax, x, y, w, h, text, fill="white", lw=0.8, ls="-", fs=8.5):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=K, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.2)


def arr(ax, p1, p2, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=8, lw=0.8, color=K,
                                 ls=ls, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def lab(ax, x, y, t, ha="center", fs=7.5, style="italic"):
    ax.text(x, y, t, ha=ha, va="center", fontsize=fs, style=style)


# ---------- Figure 1: architecture ----------
fig, ax = plt.subplots(figsize=(6.4, 3.3), dpi=300)
ax.set_xlim(0, 16); ax.set_ylim(0, 8.2); ax.axis("off")

# group panels
for x, w, t in [(0.2, 3.8, "Digital twin"), (4.7, 6.4, "Agent core"), (11.8, 4.0, "Continual & safety layer")]:
    ax.add_patch(Rectangle((x, 0.3), w, 7.2, fc=GREY, ec="#777777", lw=0.6, ls=(0, (3, 2))))
    ax.text(x + w / 2, 7.8, t, ha="center", va="center", fontsize=9, fontweight="bold")

box(ax, 0.6, 4.6, 3.0, 2.4, "Scenario\ngenerator\n(terrain, weather,\nsensors, tasks)")
box(ax, 0.6, 1.0, 3.0, 2.6, "Physics\nsimulator")

box(ax, 5.1, 5.2, 2.5, 1.6, "Encoder")
box(ax, 8.2, 5.2, 2.5, 1.6, "Latent world\nmodel $(h_t, z_t)$")
box(ax, 8.2, 2.6, 2.5, 1.6, "Imagined\nrollouts")
box(ax, 5.1, 2.6, 2.5, 1.6, "Actor /\ncritic")

box(ax, 12.2, 5.2, 3.2, 1.6, "Novelty\ndetector")
box(ax, 12.2, 3.0, 3.2, 1.6, "Replay +\nconsolidation")
box(ax, 12.2, 0.8, 3.2, 1.6, "Safety\nsupervisor")

arr(ax, (2.1, 4.6), (2.1, 3.6))
arr(ax, (3.6, 3.1), (5.1, 5.6)); lab(ax, 4.0, 4.7, "$o_t, r_t$")
arr(ax, (7.6, 6.0), (8.2, 6.0))
arr(ax, (9.45, 5.2), (9.45, 4.2))
arr(ax, (8.2, 3.4), (7.6, 3.4))
arr(ax, (10.7, 6.0), (12.2, 6.0)); lab(ax, 11.45, 6.35, "error")
arr(ax, (13.8, 5.2), (13.8, 4.6))
arr(ax, (12.2, 3.8), (10.7, 5.5)); lab(ax, 11.2, 4.25, "update")
arr(ax, (6.35, 2.6), (12.2, 1.6), rad=0.12); lab(ax, 9.3, 1.55, "$a_t$")
arr(ax, (12.2, 1.1), (3.6, 1.6), rad=0.0); lab(ax, 8.0, 0.95, "safe action")
fig.savefig("p_fig1.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- Figure 2: curriculum ----------
fig, ax = plt.subplots(figsize=(6.4, 1.9), dpi=300)
ax.set_xlim(0, 16); ax.set_ylim(-1.4, 3.2); ax.axis("off")
names = ["Stage 0\nFlat terrain", "Stage 1\nSlopes", "Stage 2\nFog / low light", "Stage 3\nGPS loss", "Stage 4\nNew task"]
w = 2.2
for i, n in enumerate(names):
    x = 0.2 + i * w
    box(ax, x, 0.6, w, 1.6, n, fill=GREY if i % 2 else "white")
    ax.plot(x + w, 0.0, marker="v", color=K, ms=5)
box(ax, 11.6, 0.6, 2.0, 1.6, "Zero-shot\ntest\n(frozen)", ls="--")
box(ax, 13.8, 0.6, 2.0, 1.6, "Adaptation\ntest")
arr(ax, (0.2, 2.75), (15.8, 2.75))
ax.text(0.2, 3.05, "Simulated lifetime", fontsize=8, va="center", style="italic")
ax.plot(10.6, -0.9, marker="v", color=K, ms=5)
ax.text(10.85, -0.9, "retention evaluation on all earlier stages", fontsize=7.5, va="center")
fig.savefig("p_fig2.png", bbox_inches="tight", facecolor="white")
