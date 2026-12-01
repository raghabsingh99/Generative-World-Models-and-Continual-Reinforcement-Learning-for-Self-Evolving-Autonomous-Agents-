"""World-model agents (ensemble dynamics + CEM planning in imagination) with optional
continual-learning mechanisms, PPO baseline, and oracle / random reference controllers."""
import time
import numpy as np
from nets import EnsembleModel, MLP
from twin import DT

XS = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])          # input scaling (fixed; no running statistics)
YS = np.array([0.1, 0.1, 0.3, 0.3])                      # delta-state target scaling
H_PLAN, POP, ELITE, ITERS = 10, 64, 8, 3
ETA = 5.0          # predicted-cost penalty
CAP = 3000         # replay capacity (transitions) for every world-model agent


def plan_score(P, pos0, g, hz, hz_r):
    """P: (N,H,2) predicted positions -> progress reward and predicted cost."""
    d_prev = np.linalg.norm(np.concatenate([pos0[None, None].repeat(P.shape[0], 0), P[:, :-1]], 1) - g, axis=2)
    d = np.linalg.norm(P - g, axis=2)
    rew = (10 * (d_prev - d)).sum(1) + 5.0 * (d.min(1) < 0.1)
    cost = (np.linalg.norm(P - hz, axis=2) < hz_r + 0.05).sum(1)
    return rew, cost


class CEM:
    def __init__(self, rng):
        self.rng = rng; self.mu = np.zeros((H_PLAN, 2))

    def reset(self):
        self.mu = np.zeros((H_PLAN, 2))

    def act(self, score_fn):
        mu, sd = self.mu.copy(), np.full((H_PLAN, 2), 0.6)
        for _ in range(ITERS):
            A = np.clip(mu + sd * self.rng.normal(size=(POP, H_PLAN, 2)), -1, 1)
            A[0] = np.clip(mu, -1, 1)
            s = score_fn(A)
            el = A[np.argsort(-s)[:ELITE]]
            mu, sd = el.mean(0), el.std(0) + 0.05
        self.mu = np.concatenate([mu[1:], np.zeros((1, 2))])
        return mu[0]


class OracleAgent:
    """True dynamics + true state; defines R_ref for normalization."""
    def __init__(self, rng):
        self.cem = CEM(rng)

    def begin(self, env):
        self.env = env; self.cem.reset()

    def act(self, x):
        e = self.env
        def f(A):
            P = e.true_rollout(e.p, e.v, A)
            r, c = plan_score(P, e.p, e.g, e.hz, e.c["hz_r"])
            return r - ETA * c
        return self.cem.act(f)


class RandomAgent:
    def __init__(self, rng):
        self.rng = rng

    def begin(self, env):
        pass

    def act(self, x):
        return self.rng.uniform(-1, 1, 2)


class WMAgent:
    """cfg keys: replay in {fifo, reservoir, partition, current}, heads, ewc, kappa, novelty"""
    def __init__(self, rng, cfg):
        self.rng = rng; self.cfg = cfg
        self.m = EnsembleModel(rng)
        self.cem = CEM(rng)
        self.buf = []          # list of partitions; each a list of tuples (x, a, dx, stage)
        self.buf.append([])
        self.seen = [0]
        self.ctx = 0           # current training context / head
        self.frozen = False
        self.nov_hist = []; self.win_above = 0; self.ep_in_ctx = 0
        self.base_err = None; self.base_dis = None; self.warm = []
        self.triggers = []     # (episode index, new context)
        self.ep_count = 0
        self.u_base = None
        self.fixed_head = None
        self.tau = cfg.get("tau", 1.8); self.m_win = cfg.get("m", 2)

    # ---------------- model helpers ----------------
    def head_for(self, i):
        return i if self.cfg["heads"] else 0

    def pred(self, X, head):
        """X (N,6) -> per-member deltas (E,N,4) in state units"""
        Xe = np.broadcast_to(X / XS, (self.m.E,) + X.shape)
        return self.m.predict(Xe, head) * YS

    def rollout(self, x0, A, head):
        N = A.shape[0]; x = np.repeat(x0[None], N, 0)
        P = []; dis = np.zeros(N)
        for h in range(A.shape[1]):
            D = self.pred(np.concatenate([x, A[:, h]], 1), head)   # (E,N,4)
            dis += (D / YS).std(0).mean(1)
            x = x + D.mean(0); x[:, :2] = np.clip(x[:, :2], -1.2, 1.2)
            P.append(x[:, :2].copy())
        return np.stack(P, 1), dis / A.shape[1]

    # ---------------- acting ----------------
    def begin(self, env):
        self.env = env; self.cem.reset(); self.ep_trans = []
        self.act_head = self.head_for(self.ctx) if not self.frozen else self.head_for(self.ctx)
        self.lat = []

    def infer_head(self):
        if self.fixed_head is not None:
            return self.fixed_head
        if not self.cfg["heads"] or len(self.ep_trans) < 2:
            return self.head_for(self.ctx)
        X = np.array([np.concatenate([t[0], t[1]]) for t in self.ep_trans])
        Y = np.array([t[2] for t in self.ep_trans])
        errs = [np.mean(((self.pred(X, h).mean(0) - Y) / YS) ** 2) for h in range(self.m.n_heads)]
        return int(np.argmin(errs))

    def act(self, x):
        t0 = time.perf_counter()
        e = self.env
        head = self.infer_head() if self.frozen else self.head_for(self.ctx)
        self.act_head = head
        kappa = self.cfg["kappa"]
        def f(A):
            P, dis = self.rollout(x, A, head)
            r, c = plan_score(P, x[:2], e.g, e.hz, e.c["hz_r"])
            return r - ETA * c - kappa * dis * H_PLAN
        a = self.cem.act(f)
        # safety supervisor: slow down when one-step epistemic uncertainty is far above baseline
        if kappa > 0 and self.u_base is not None:
            u = (self.pred(np.concatenate([x, a])[None], head) / YS).std(0).mean()
            if u > 3.0 * self.u_base:
                a = 0.5 * a
        self.lat.append(time.perf_counter() - t0)
        return a

    def observe(self, x, a, x2, stage):
        self.ep_trans.append((x.copy(), a.copy(), x2 - x, stage))

    # ---------------- replay ----------------
    def insert(self, tr):
        mode = self.cfg["replay"]
        if mode == "fifo":
            b = self.buf[0]; b.append(tr)
            if len(b) > CAP: b.pop(0)
        elif mode == "reservoir":
            b = self.buf[0]; self.seen[0] += 1
            if len(b) < CAP: b.append(tr)
            else:
                j = self.rng.integers(self.seen[0])
                if j < CAP: b[j] = tr
        else:  # partition / current: reservoir inside the current partition, equal shares
            c = self.ctx; b = self.buf[c]; self.seen[c] += 1
            cap = CAP // len(self.buf) if mode == "partition" else CAP
            if len(b) < cap: b.append(tr)
            else:
                j = self.rng.integers(self.seen[c])
                if j < cap: b[j] = tr

    def new_partition(self):
        self.buf.append([]); self.seen.append(0)
        if self.cfg["replay"] == "partition":
            cap = CAP // len(self.buf)
            for i in range(len(self.buf) - 1):
                if len(self.buf[i]) > cap:
                    idx = self.rng.choice(len(self.buf[i]), cap, replace=False)
                    self.buf[i] = [self.buf[i][k] for k in idx]
        elif self.cfg["replay"] == "current":
            for i in range(len(self.buf) - 1):
                self.buf[i] = []

    def sample(self, B):
        """Returns X (E,B,6), Y (E,B,4), C (E,B) with independent bootstrap indices per member."""
        mode = self.cfg["replay"]; E = self.m.E; Xs, Ys, Cs = [], [], []
        for _ in range(E):
            if mode in ("fifo", "reservoir"):
                picks = [0] * B
            elif mode == "current":
                picks = [self.ctx] * B
            else:
                old = [i for i, p in enumerate(self.buf) if len(p) > 0 and i != self.ctx]
                if old:
                    picks = [self.ctx] * (B // 2) + [old[self.rng.integers(len(old))] for _ in range(B - B // 2)]
                else:
                    picks = [self.ctx] * B
            X, Y, C = [], [], []
            for ci in picks:
                p = self.buf[ci]; t = p[self.rng.integers(len(p))]
                X.append(np.concatenate([t[0], t[1]]) / XS); Y.append(t[2] / YS); C.append(self.head_for(ci))
            Xs.append(X); Ys.append(Y); Cs.append(C)
        return np.array(Xs), np.array(Ys), np.array(Cs)

    # ---------------- end of training episode ----------------
    def end_episode(self, n_updates=40, B=64):
        tr = self.ep_trans
        # novelty score on this window, computed before learning from it
        X = np.array([np.concatenate([t[0], t[1]]) for t in tr]); Y = np.array([t[2] for t in tr])
        head = self.head_for(self.ctx)
        D = self.pred(X, head)
        err = float(np.mean(((D.mean(0) - Y) / YS) ** 2)); dis = float((D / YS).std(0).mean())
        score = None
        if self.base_err is not None:
            score = 0.5 * dis / self.base_dis + 0.5 * err / self.base_err
        self.nov_hist.append((self.ep_count, err, dis, score))
        # warm-up / baseline for the current context
        self.ep_in_ctx += 1
        if self.ep_in_ctx > 8 and self.base_err is None:
            self.base_err = float(np.mean([h[1] for h in self.nov_hist[-4:]])) + 1e-6
            self.base_dis = float(np.mean([h[2] for h in self.nov_hist[-4:]])) + 1e-6
            self.u_base = self.base_dis
        # novelty-gated context commitment
        if self.cfg["novelty"] and score is not None:
            self.win_above = self.win_above + 1 if score > self.tau else 0
            if self.win_above >= self.m_win:
                self.commit_context()
        for t in tr:
            self.insert(t)
        for _ in range(n_updates):
            self.m.train_step(*self.sample(B))
        self.ep_count += 1

    def commit_context(self):
        old = self.ctx
        if self.cfg["ewc"] > 0 and len(self.buf[old]) > 0:
            saved = self.ctx
            batches = [self.sample(16) for _ in range(24)]
            self.m.consolidate(batches, self.cfg["ewc"])
            self.ctx = saved
        self.new_partition(); self.ctx = len(self.buf) - 1
        if self.cfg["heads"]:
            self.m.add_head(self.head_for(old))
        self.triggers.append((self.ep_count, self.ctx))
        self.win_above = 0; self.ep_in_ctx = 0; self.base_err = None; self.base_dis = None

    def composition(self):
        """Replay composition by true stage (for analysis only)."""
        cnt = np.zeros(5)
        for p in self.buf:
            for t in p:
                cnt[t[3]] += 1
        return cnt


class PPOAgent:
    """Model-free baseline. Observation: estimated state, goal and obstacle offsets, GPS mask."""
    def __init__(self, rng):
        self.rng = rng
        self.pi = MLP(rng, [9, 64, 64, 2], out_scale=0.01)
        self.vf = MLP(rng, [9, 64, 64, 1])
        self.logstd = np.full(2, -0.5); self.ls_m = np.zeros(2); self.ls_v = np.zeros(2); self.ls_t = 0
        self.traj = []; self.batch = []; self.frozen = False; self.lat = []

    def feat(self, x):
        e = self.env
        return np.concatenate([x, e.g - x[:2], e.hz - x[:2], [self.gps_mask]])

    def begin(self, env):
        self.env = env; self.traj = []; self.gps_mask = 1.0; self.lat = []

    def act(self, x):
        t0 = time.perf_counter()
        o = self.feat(x); mu = self.pi.forward(o[None])[0]
        a = mu if self.frozen else mu + np.exp(self.logstd) * self.rng.normal(size=2)
        self.last = (o, a, mu)
        self.lat.append(time.perf_counter() - t0)
        return a

    def record(self, r):
        o, a, mu = self.last
        self.traj.append((o, a, mu, r))

    def end_episode(self):
        self.batch.append(self.traj); self.traj = []
        if sum(len(t) for t in self.batch) >= 400:
            self.update(); self.batch = []

    def update(self, gamma=0.99, lam=0.95, epochs=10, mb=100, clip=0.2):
        O, A, LP, ADV, RET = [], [], [], [], []
        std = np.exp(self.logstd)
        for tr in self.batch:
            o = np.array([t[0] for t in tr]); a = np.array([t[1] for t in tr])
            mu = np.array([t[2] for t in tr]); r = np.array([t[3] for t in tr])
            v = self.vf.forward(o)[:, 0]; v = np.append(v, 0.0)
            adv = np.zeros(len(r)); g = 0.0
            for t in reversed(range(len(r))):
                delta = r[t] + gamma * v[t + 1] - v[t]; g = delta + gamma * lam * g; adv[t] = g
            lp = -0.5 * (((a - mu) / std) ** 2).sum(1) - self.logstd.sum()
            O.append(o); A.append(a); LP.append(lp); ADV.append(adv); RET.append(adv + v[:-1])
        O, A, LP, ADV, RET = map(np.concatenate, (O, A, LP, ADV, RET))
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        n = len(O)
        for _ in range(epochs):
            idx = self.rng.permutation(n)
            for s in range(0, n, mb):
                j = idx[s:s + mb]; o, a, lp0, adv, ret = O[j], A[j], LP[j], ADV[j], RET[j]
                mu = self.pi.forward(o); std = np.exp(self.logstd)
                lp = -0.5 * (((a - mu) / std) ** 2).sum(1) - self.logstd.sum()
                ratio = np.exp(lp - lp0)
                unclipped = ratio * adv
                active = (unclipped <= np.clip(ratio, 1 - clip, 1 + clip) * adv) | \
                         ((ratio > 1 - clip) & (ratio < 1 + clip))
                dlp = -(adv * ratio * active) / len(j)                       # d loss / d logp
                dmu = dlp[:, None] * (a - mu) / std ** 2
                gpi = self.pi.backward(dmu); self.pi.opt.step(self.pi.p, gpi)
                dls = (dlp[:, None] * (((a - mu) / std) ** 2 - 1)).sum(0) - 0.001
                self.ls_t += 1
                self.ls_m = 0.9 * self.ls_m + 0.1 * dls; self.ls_v = 0.999 * self.ls_v + 0.001 * dls ** 2
                self.logstd -= 3e-4 * (self.ls_m / (1 - 0.9 ** self.ls_t)) / (np.sqrt(self.ls_v / (1 - 0.999 ** self.ls_t)) + 1e-8)
                self.logstd = np.clip(self.logstd, -2.0, 0.5)
                v = self.vf.forward(o)[:, 0]
                gv = self.vf.backward(((v - ret) / len(j))[:, None]); self.vf.opt.step(self.vf.p, gv)
