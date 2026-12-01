"""Compute pilot metrics and figures from logs/. Every number in the manuscript comes from here."""
import pickle, json, os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from twin import HELDOUT, STAGE_NAMES
from nets import EnsembleModel

REF = pickle.load(open("logs/ref.pkl", "rb"))
SEEDS = list(range(1, 11)); SEEDS5 = [1, 2, 3, 4, 5]
MAIN = ["B1", "B2", "B3", "P"]; ABL = ["A1", "A2", "A3", "A4"]
SENS = ["P-tau1.5", "P-tau2.2", "P-m1", "P-m3", "P-lam0.3", "P-lam3"]
ORD = ["P-ord", "B2-ord"]
LABEL = {"B1": "PPO (model-free)", "B2": "World model, non-continual", "B3": "World model + replay",
         "P": "Full proposed method", "A1": "No replay", "A2": "No consolidation",
         "A3": "No context inference", "A4": "No uncertainty gate",
         "P-tau1.5": "τ = 1.5", "P-tau2.2": "τ = 2.2", "P-m1": "m = 1", "P-m3": "m = 3",
         "P-lam0.3": "λ = 0.3", "P-lam3": "λ = 3", "P-ord": "Proposed, alternative order",
         "B2-ord": "WM non-continual, alternative order"}
SHORT = {"B1": "PPO", "B2": "WM (FIFO)", "B3": "WM + replay", "P": "Proposed"}
COL = {"P": "#2a78d6", "B2": "#eb6834", "B3": "#1baf7a", "B1": "#4a3aa7"}
LS = {"P": "-", "B2": "--", "B3": "-.", "B1": ":"}
ZS = list(HELDOUT.keys())
YS = np.array([0.1, 0.1, 0.3, 0.3])
T95 = lambda n: stats.t.ppf(0.975, n - 1)

plt.rcParams.update({"font.family": "Liberation Serif", "mathtext.fontset": "stix", "font.size": 9,
                     "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in",
                     "legend.frameon": False, "savefig.dpi": 300})


def load(m, seeds):
    return [pickle.load(open(f"logs/{m}_{s}.pkl", "rb")) for s in seeds]


def norm(R, key):
    r = REF[key]; return (R - r["rand"]) / (r["ref"] - r["rand"])


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    return float(x.mean()), float(T95(n) * x.std(ddof=1) / np.sqrt(n))


def fmt(x, d=2, pct=False):
    m, h = ci(x)
    return f"{100 * m:.0f} ± {100 * h:.0f}" if pct else f"{m:.{d}f} ± {h:.{d}f}"


def seed_metrics(lg):
    order = lg["order"]; pos = {j: p for p, j in enumerate(order)}
    Rn = np.array([[norm(lg["retention"][k, j], f"S{j}") for j in range(5)] for k in range(5)])  # [position, stage]
    tr = lg["train"]
    trn = np.array([norm(t[2], f"S{t[0]}") for t in tr]); st = np.array([t[0] for t in tr])
    early = [j for j in range(5) if pos[j] < 4]
    forget = np.mean([max(Rn[k, j] for k in range(pos[j], 4)) - Rn[4, j] for j in early])
    bwt = np.mean([Rn[4, j] - Rn[pos[j], j] for j in early])
    retention = np.mean([min(1.0, Rn[4, j] / max(0.05, max(Rn[k, j] for k in range(pos[j], 5)))) for j in early])
    later = [j for j in range(5) if pos[j] >= 1]
    adapt = np.mean([trn[st == j][:12].mean() for j in later])
    b = [norm(lg["b0"][j], f"S{j}") for j in range(5)]
    ft = np.mean([Rn[pos[j] - 1, j] - b[j] for j in later])
    zs_S = {c: np.mean([e["S"] for e in lg["zs"][c]]) for c in ZS}
    zs_C = {c: np.mean([e["C"] for e in lg["zs"][c]]) for c in ZS}
    zs_R = {c: np.mean([norm(e["R"], c) for e in lg["zs"][c]]) for c in ZS}
    zsf = {c: np.mean([e["S"] for e in lg["zs_fixed"][c]]) for c in ZS} if lg.get("zs_fixed") else None
    eff = []
    for c in ZS:
        for e in lg["zs"][c]:
            if e["S"] > 0:
                L = np.sum(np.linalg.norm(np.diff(e["path"], axis=0), axis=1))
                eff.append(np.linalg.norm(e["path"][0] - e["g"]) / max(L, 1e-6))
    return dict(Rn=Rn, final=Rn[4].mean(), forget=forget, bwt=bwt, retention=retention, adapt=adapt, ft=ft,
                zsS=np.mean(list(zs_S.values())), zsC=np.mean(list(zs_C.values())), zsR=np.mean(list(zs_R.values())),
                zs_S=zs_S, zs_C=zs_C, zs_R=zs_R, zsF=np.mean(list(zsf.values())) if zsf else np.nan, zs_F=zsf,
                eff=np.mean(eff) if eff else np.nan, lat=lg["latency_ms"], params=lg["n_params"], trn=trn,
                wall=lg["wall"], ntrig=len(lg.get("triggers", [])), trig=lg.get("triggers", []))


LOGS = {m: load(m, SEEDS) for m in MAIN + ABL}
LOGS.update({m: load(m, SEEDS5) for m in SENS + ORD})
M = {m: [seed_metrics(lg) for lg in LOGS[m]] for m in LOGS}
col = lambda m, k: [d[k] for d in M[m]]
col5 = lambda m, k: [d[k] for d in M[m][:5]]

T = {"n_seeds_main": len(SEEDS), "n_seeds_sens": len(SEEDS5)}
T["main"] = [[LABEL[m], fmt(col(m, "final")), fmt(col(m, "forget")), fmt(col(m, "ft")), fmt(col(m, "adapt"))] for m in MAIN]
T["zs"] = [[LABEL[m], fmt(col(m, "zsS"), pct=True), fmt(col(m, "zsC")), fmt(col(m, "eff")), fmt(col(m, "zsR")),
            f"{np.mean(col(m, 'lat')):.2f}"] for m in MAIN]
T["summary"] = {m: {k: ci(col(m, k)) for k in ["final", "forget", "bwt", "retention", "adapt", "ft", "zsS", "zsC", "zsR", "eff", "zsF"]
                    if not (k == "zsF" and m not in ("P", "A1", "A2", "A4"))} for m in M}
T["zs_by"] = {m: {c: ci([d["zs_S"][c] for d in M[m]]) for c in ZS} for m in MAIN + ABL}
T["zsC_by"] = {m: {c: ci([d["zs_C"][c] for d in M[m]]) for c in ZS} for m in MAIN}
T["zsF_by"] = {c: ci([d["zs_F"][c] for d in M["P"]]) for c in ZS}

# paired tests with Holm correction over the pre-declared family (P vs each baseline, 6 metrics)
fam = []
for base in ["B1", "B2", "B3"]:
    for k in ["final", "forget", "adapt", "ft", "zsS", "zsC"]:
        a, b = np.array(col("P", k)), np.array(col(base, k))
        d = a - b; m_, h_ = ci(d)
        p = float(stats.ttest_rel(a, b).pvalue) if np.std(d) > 0 else 1.0
        fam.append([f"P-{base}:{k}", m_, h_, p])
ps = np.array([f[3] for f in fam]); order_ = np.argsort(ps); adj = np.empty(len(ps)); run_max = 0
for r, i in enumerate(order_):
    run_max = max(run_max, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run_max
T["paired"] = {f[0]: dict(diff=f[1], ci=f[2], p=f[3], p_holm=float(a)) for f, a in zip(fam, adj)}

# ablations relative to P (10 seeds, paired)
T["abl"] = []
for m in ABL + ["B1"]:
    row = [LABEL[m] if m != "B1" else "No imagination (B1)"]
    for k in ["retention", "adapt", "zsS", "zsC"]:
        d = np.array(col(m, k)) - np.array(col("P", k)); mm, hh = ci(d)
        row.append(f"{mm:+.2f} ± {hh:.2f}" if k != "zsS" else f"{100 * mm:+.0f} ± {100 * hh:.0f}")
    row.append(f"{np.mean(col(m, 'lat')) - np.mean(col('P', 'lat')):+.1f}")
    T["abl"].append(row)

# sensitivity (5 seeds; compared with P on the same 5 seeds)
T["sens"] = [["Default (τ = 1.8, m = 2, λ = 1)", fmt(col5("P", "final")), fmt(col5("P", "forget")),
              fmt(col5("P", "zsS"), pct=True), f"{np.mean(col5('P', 'ntrig')):.1f}"]]
for m in SENS:
    T["sens"].append([LABEL[m], fmt(col(m, "final")), fmt(col(m, "forget")), fmt(col(m, "zsS"), pct=True),
                      f"{np.mean(col(m, 'ntrig')):.1f}"])
T["order"] = {m: {k: ci(col(m, k)) for k in ["final", "forget", "ft", "adapt"]} for m in ORD}
T["order"]["P5"] = {k: ci(col5("P", k)) for k in ["final", "forget", "ft", "adapt"]}
T["order"]["B25"] = {k: ci(col5("B2", k)) for k in ["final", "forget", "ft", "adapt"]}
dd = np.array(col("P-ord", "forget")) - np.array(col("B2-ord", "forget"))
T["order"]["P-B2_forget_p"] = float(stats.ttest_rel(col("P-ord", "forget"), col("B2-ord", "forget")).pvalue)
T["order"]["P-B2_final_p"] = float(stats.ttest_rel(col("P-ord", "final"), col("B2-ord", "final")).pvalue)
T["triggers"] = {m: [d["trig"] for d in M[m]] for m in ["P"] + SENS + ["P-ord"]}
T["params"] = {m: int(np.mean(col(m, "params"))) for m in MAIN + ABL}
T["wall_min"] = {m: float(np.mean(col(m, "wall")) / 60) for m in MAIN + ABL}
T["latency"] = {m: float(np.mean(col(m, "lat"))) for m in MAIN}
T["retention_P"] = np.mean([d["Rn"] for d in M["P"]], 0).round(2).tolist()
T["retention_B2"] = np.mean([d["Rn"] for d in M["B2"]], 0).round(2).tolist()
T["ref"] = {k: {a: float(b) for a, b in v.items()} for k, v in REF.items()}


def box_axes(ax):
    ax.tick_params(top=True, right=True)


# Fig: learning curves
fig, ax = plt.subplots(figsize=(6.4, 2.8))
for m in MAIN:
    Y = np.array([d["trn"] for d in M[m]]); k = 5
    Ys = np.array([np.convolve(y, np.ones(k) / k, mode="valid") for y in Y]); x = np.arange(Ys.shape[1]) + k // 2
    mu = Ys.mean(0); h = T95(len(Y)) * Ys.std(0, ddof=1) / np.sqrt(len(Y))
    ax.plot(x, mu, color=COL[m], ls=LS[m], lw=1.2, label=SHORT[m])
    ax.fill_between(x, mu - h, mu + h, color=COL[m], alpha=0.15, lw=0)
for b in range(1, 5):
    ax.axvline(50 * b, color="0.5", lw=0.6, ls=":")
for s in range(5):
    ax.text(50 * s + 25, 1.12, STAGE_NAMES[s], ha="center", fontsize=8)
ax.set_xlim(0, 250); ax.set_ylim(-0.4, 1.2); ax.set_xlabel("Training episode"); ax.set_ylabel("Normalized return")
ax.legend(loc="lower right", ncol=4, fontsize=8); box_axes(ax)
fig.savefig("fig_learning.png", bbox_inches="tight"); plt.close(fig)

# Fig: retention matrices
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9))
for ax, m in zip(axs, ["B2", "P"]):
    A = np.mean([d["Rn"] for d in M[m]], 0)
    im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if A[i, j] > 0.6 else "black")
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xlabel("Evaluated on stage $j$"); ax.set_ylabel("After training stage $k$"); ax.set_title(LABEL[m], fontsize=9)
cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02); cb.set_label("Normalized return", fontsize=8)
fig.savefig("fig_retention.png", bbox_inches="tight"); plt.close(fig)

# Fig: zero-shot by category
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6)); w = 0.2; x = np.arange(len(ZS))
for i, m in enumerate(MAIN):
    for ax, key, sc, hi in [(axs[0], "zs_S", 100, 100), (axs[1], "zs_C", 1, None)]:
        vals = np.array([[d[key][c] for c in ZS] for d in M[m]]) * sc
        mu = vals.mean(0); h = T95(len(vals)) * vals.std(0, ddof=1) / np.sqrt(len(vals))
        lo = np.minimum(h, mu); up = h if hi is None else np.minimum(h, hi - mu)
        ax.bar(x + (i - 1.5) * w, mu, w * 0.92, color=COL[m], label=SHORT[m], yerr=[lo, up], error_kw=dict(lw=0.6, capsize=1.5))
for ax, yl in zip(axs, ["Zero-shot success (%)", "Collision steps per episode"]):
    ax.set_xticks(x); ax.set_xticklabels(["Terrain", "Visual", "Sensor", "Task", "Comp."], fontsize=8)
    ax.set_ylabel(yl); box_axes(ax); ax.set_ylim(bottom=0)
axs[0].set_ylim(0, 105)
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(); fig.savefig("fig_zeroshot.png", bbox_inches="tight"); plt.close(fig)

# Fig: uncertainty vs realized error
fig, ax = plt.subplots(figsize=(4.3, 2.8)); T["spearman"] = {}
for m in ["B3", "P"]:
    U, Er = [], []
    for lg in LOGS[m]:
        for c in ZS:
            for e in lg["zs"][c]:
                for (u, er, _) in e["rel"]:
                    U.append(u); Er.append(er)
    U, Er = np.array(U), np.array(Er)
    qs = np.quantile(U, np.linspace(0, 1, 11)); idx = np.clip(np.digitize(U, qs[1:-1]), 0, 9)
    mu = np.array([Er[idx == b].mean() for b in range(10)]); um = np.array([U[idx == b].mean() for b in range(10)])
    se = np.array([Er[idx == b].std() / np.sqrt((idx == b).sum()) for b in range(10)])
    ax.errorbar(um, mu, yerr=1.96 * se, color=COL[m], ls=LS[m], marker="o", ms=3, lw=1, capsize=1.5, label=SHORT[m])
    T["spearman"][m] = float(stats.spearmanr(U, Er).correlation)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Ensemble disagreement (s.d. of predicted change)"); ax.set_ylabel("Realized one-step squared error")
ax.legend(fontsize=8, loc="upper left"); box_axes(ax)
fig.savefig("fig_reliability.png", bbox_inches="tight"); plt.close(fig)

# Fig: forgetting vs adaptation
fig, ax = plt.subplots(figsize=(4.6, 3.0))
OFF = {"P": (8, -11, "left"), "A1": (6, -10, "left"), "A2": (-6, -12, "right"), "A3": (6, 5, "left"),
       "A4": (6, 6, "left"), "B2": (6, -12, "left"), "B3": (6, 7, "left")}
for m in ["B2", "B3", "P"] + ABL:
    fx, hx = ci(col(m, "forget")); ay, hy = ci(col(m, "adapt"))
    c = COL.get(m, "0.35"); mk = "o" if m in COL else "s"
    ax.errorbar(fx, ay, xerr=hx, yerr=hy, fmt=mk, color=c, ms=4.5, lw=0.7, capsize=1.5, mfc=c if m in COL else "white")
    dx, dy, ha = OFF[m]
    ax.annotate(SHORT.get(m, LABEL[m]), (fx, ay), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, ha=ha)
ax.set_xlabel("Mean forgetting (lower is better)"); ax.set_ylabel("Adaptation AUC (higher is better)"); box_axes(ax)
fig.savefig("fig_pareto.png", bbox_inches="tight"); plt.close(fig)


# Fig: open-loop error vs horizon
def horizon_err(lg, Hmax=25):
    em = EnsembleModel(np.random.default_rng(0)); em.p = lg["model"]; errs = np.zeros(Hmax); cnt = np.zeros(Hmax)
    for j in range(5):
        for e in lg["final_eval"][j]:
            tr = e["traj"]
            if tr is None or len(tr) < 6:
                continue
            X0 = np.array([t[0] for t in tr]); A = np.array([t[1] for t in tr]); D = np.array([t[2] for t in tr])
            XA = np.broadcast_to(np.concatenate([X0, A], 1), (5, len(A), 6))
            h = int(np.argmin([np.mean(((em.predict(XA, hh).mean(0) * YS - D) / YS) ** 2) for hh in range(em.n_heads)]))
            for s0 in range(0, len(tr) - 1, 3):
                x = X0[s0].copy()
                for k in range(min(Hmax, len(tr) - s0)):
                    x = x + em.predict(np.broadcast_to(np.concatenate([x, A[s0 + k]])[None], (5, 1, 6)), h).mean(0)[0] * YS
                    errs[k] += np.linalg.norm(x[:2] - (X0[s0 + k] + D[s0 + k])[:2]); cnt[k] += 1
    return errs / np.maximum(cnt, 1)


fig, ax = plt.subplots(figsize=(4.4, 2.8)); HE = {}
for m in ["B2", "B3", "P"]:
    E = np.array([horizon_err(lg) for lg in LOGS[m]]); HE[m] = E.mean(0)
    mu = E.mean(0); h = T95(len(E)) * E.std(0, ddof=1) / np.sqrt(len(E)); hx = np.arange(1, len(mu) + 1)
    ax.plot(hx, mu, color=COL[m], ls=LS[m], lw=1.2, label=SHORT[m]); ax.fill_between(hx, mu - h, mu + h, color=COL[m], alpha=0.15, lw=0)
for hh in (5, 10, 15):
    ax.axvline(hh, color="0.7", lw=0.5, ls=":")
ax.set_xlabel("Open-loop prediction horizon (steps)"); ax.set_ylabel("Position error (arena units)")
ax.set_xlim(1, 25); ax.set_ylim(bottom=0); ax.legend(fontsize=8, loc="upper left"); box_axes(ax)
fig.savefig("fig_horizon.png", bbox_inches="tight"); plt.close(fig)
T["horizon_err"] = {m: [float(HE[m][i]) for i in (0, 4, 9, 14, 24)] for m in HE}

# Fig: replay composition (seed 1)
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
blues = ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "#f0f0f0"]
for ax, m in zip(axs, ["B3", "P"]):
    C = np.array(LOGS[m][0]["comp"]); C = C / np.maximum(C.sum(1, keepdims=True), 1)
    ax.stackplot(np.arange(len(C)), C.T, colors=blues, edgecolor="white", lw=0.3, labels=[f"Stage {s}" for s in range(5)])
    if m == "P":
        for (ep, c) in LOGS[m][0]["triggers"]:
            ax.axvline(ep, color="black", lw=0.8, ls="--")
    for b in range(1, 5):
        ax.axvline(50 * b, color="0.4", lw=0.5, ls=":")
    ax.set_title(LABEL[m], fontsize=9); ax.set_xlabel("Training episode"); ax.set_xlim(0, 249); box_axes(ax)
axs[0].set_ylabel("Share of replay buffer"); axs[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig.savefig("fig_replay.png", bbox_inches="tight"); plt.close(fig)

# Fig: trajectories, selected by a fixed rule (seed 1, proposed agent, held-out conditions)
eps = [(c, e, np.mean([r[0] for r in e["rel"]]) if e["rel"] else 0) for c in ZS for e in LOGS["P"][0]["zs"][c]]
succ = [t for t in eps if t[1]["S"] > 0]
fail = [t for t in eps if t[1]["S"] == 0]
pick = [min(succ, key=lambda t: t[2]), max(succ, key=lambda t: t[2]),
        max(fail, key=lambda t: (t[1]["C"], np.linalg.norm(t[1]["path"][-1] - t[1]["g"])))]
fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.3))
for ax, (c, e, u), ttl in zip(axs, pick, ["Lowest-uncertainty success", "Highest-uncertainty success", "Worst failure"]):
    ax.add_patch(plt.Circle(e["hz"], e["hz_r"], color="0.8", lw=0))
    P = e["path"]; ax.plot(P[:, 0], P[:, 1], color="black", lw=1)
    ax.plot(*P[0], "o", color="black", ms=3.5); ax.plot(*e["g"], "*", color=COL["P"], ms=8)
    ax.add_patch(plt.Circle(e["g"], 0.1, fill=False, color=COL["P"], lw=0.6, ls="--"))
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{ttl}\n{c}; collision steps = {int(e['C'])}", fontsize=8)
fig.savefig("fig_traj.png", bbox_inches="tight"); plt.close(fig)
T["traj_pick"] = [(c, float(e["S"]), float(e["C"]), float(u)) for c, e, u in pick]

json.dump(T, open("results.json", "w"), indent=1, default=float)
for k in ["main", "zs", "abl", "sens"]:
    print(k); [print("  ", r) for r in T[k]]
for k, v in T["paired"].items():
    print(k, {a: round(b, 4) for a, b in v.items()})
print("order", T["order"]); print("zsF", T["summary"]["P"]["zsF"], T["zsF_by"])
print("spearman", T["spearman"]); print("params", T["params"]); print("horizon", T["horizon_err"])
print("triggers P", [t for t in T["triggers"]["P"]])
