"""Recurrent PPO baselines on raw observations.
B1: GRU actor-critic PPO.  B4: B1 plus online EWC, consolidated when a TD-error novelty score exceeds tau for m episodes."""
import time
import numpy as np
import jax
import jax.numpy as jnp
from jnn import mlp_init, mlp, gru_init, gru, adam_init, adam_step, tmap, n_params

OBS, ACT, HD, TMAX = 10, 2, 64, 40


def init(key):
    k = jax.random.split(key, 4)
    return {"gru": gru_init(k[0], OBS + ACT, HD), "pi": mlp_init(k[1], [HD, 64, ACT], out_scale=0.01),
            "v": mlp_init(k[2], [HD, 64, 1]), "logstd": jnp.full(ACT, -0.5)}


def run_seq(p, O, Ap):
    def f(h, x):
        h = gru(p["gru"], h, x); return h, h
    _, H = jax.lax.scan(f, jnp.zeros((O.shape[0], HD)), jnp.swapaxes(jnp.concatenate([O, Ap], -1), 0, 1))
    H = jnp.swapaxes(H, 0, 1)
    return mlp(p["pi"], H), mlp(p["v"], H)[..., 0]


@jax.jit
def step(p, h, o, ap):
    h = gru(p["gru"], h, jnp.concatenate([o, ap]))
    return h, mlp(p["pi"], h), mlp(p["v"], h)[0]


@jax.jit
def ppo_loss_grad(p, O, Ap, A, LP0, ADV, RET, M, F, anchor, lam):
    def loss(p):
        mu, V = run_seq(p, O, Ap); std = jnp.exp(p["logstd"])
        lp = jnp.sum(-0.5 * ((A - mu) / std) ** 2 - p["logstd"], -1)
        ratio = jnp.exp(lp - LP0)
        pg = -jnp.minimum(ratio * ADV, jnp.clip(ratio, 0.8, 1.2) * ADV)
        vl = (V - RET) ** 2
        l = jnp.sum((pg + 0.5 * vl) * M) / M.sum() - 1e-3 * jnp.sum(p["logstd"])
        pen = sum(jnp.sum(f * (a - b) ** 2) for f, a, b in zip(jax.tree_util.tree_leaves(F), jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(anchor)))
        return l + 0.5 * lam * pen
    return jax.value_and_grad(loss)(p)


@jax.jit
def fisher(p, O, Ap, A, M):
    def lp(p):
        mu, V = run_seq(p, O, Ap); std = jnp.exp(p["logstd"])
        return jnp.sum(jnp.sum(-0.5 * ((A - mu) / std) ** 2 - p["logstd"], -1) * M) / M.sum()
    return tmap(lambda g: g ** 2, jax.grad(lp)(p))


class RecurrentPPO:
    def __init__(self, seed, cfg):
        self.cfg = cfg; self.rng = np.random.default_rng(seed + 13)
        self.p = init(jax.random.PRNGKey(seed)); self.opt = adam_init(self.p)
        self.F = tmap(jnp.zeros_like, self.p); self.anchor = self.p; self.lam = 0.0
        self.batch = []; self.frozen = False; self.lat = []; self.triggers = []
        self.nov = []; self.base = None; self.ep_in_ctx = 0; self.win = 0; self.ep_count = 0
        self.tau = cfg.get("tau", 1.8); self.m_win = cfg.get("m", 2); self.fixed_head = None

    def begin(self, env, o0):
        self.h = jnp.zeros(HD); self.ap = jnp.zeros(ACT); self.o = o0; self.lat = []
        self.ep = dict(O=[o0], A=[], LP=[], R=[], V=[])

    def act(self):
        t0 = time.perf_counter()
        self.h, mu, v = step(self.p, self.h, jnp.asarray(self.o), self.ap)
        mu = np.asarray(mu); std = np.exp(np.asarray(self.p["logstd"]))
        a = mu if self.frozen else mu + std * self.rng.normal(size=ACT)
        self.ep["LP"].append(float(np.sum(-0.5 * ((a - mu) / std) ** 2 - np.log(std)))); self.ep["V"].append(float(v))
        self.lat.append(time.perf_counter() - t0)
        return np.clip(a, -1, 1) if self.frozen else a

    def observe(self, a, o2, r, c, done, success):
        self.ap = jnp.asarray(np.clip(a, -1, 1), jnp.float32); self.o = o2
        self.ep["O"].append(o2); self.ep["A"].append(a); self.ep["R"].append(r)

    def end_episode(self, stage):
        e = self.ep; T = len(e["A"]); r = np.array(e["R"]); v = np.append(np.array(e["V"]), 0.0)
        adv = np.zeros(T); g = 0.0
        for t in reversed(range(T)):
            d = r[t] + 0.99 * v[t + 1] - v[t]; g = d + 0.99 * 0.95 * g; adv[t] = g
        td = float(np.mean((r + 0.99 * v[1:] - v[:-1]) ** 2))
        if self.cfg.get("ewc", 0) > 0:                       # B4: TD-error novelty -> consolidation
            score = td / self.base if self.base else None
            self.nov.append((self.ep_count, td, 0.0, score)); self.ep_in_ctx += 1
            if self.ep_in_ctx > 8 and self.base is None:
                self.base = float(np.mean([x[1] for x in self.nov[-4:]])) + 1e-6
            if score is not None:
                self.win = self.win + 1 if score > self.tau else 0
                if self.win >= self.m_win:
                    self.consolidate()
        O = np.zeros((TMAX, OBS), np.float32); Ap = np.zeros((TMAX, ACT), np.float32); A = np.zeros((TMAX, ACT), np.float32)
        M = np.zeros(TMAX, np.float32); LP = np.zeros(TMAX, np.float32); ADV = np.zeros(TMAX, np.float32); RET = np.zeros(TMAX, np.float32)
        O[:T] = np.array(e["O"][:T]); A[:T] = np.array(e["A"]); Ap[1:T] = np.clip(np.array(e["A"][:T - 1]), -1, 1)
        M[:T] = 1; LP[:T] = e["LP"]; ADV[:T] = adv; RET[:T] = adv + v[:-1]
        self.batch.append((O, Ap, A, LP, ADV, RET, M)); self.ep_count += 1
        if sum(b[-1].sum() for b in self.batch) >= 400:
            self.update(); self.batch = []

    def update(self, epochs=10, mb=5):
        arr = [np.stack(x) for x in zip(*self.batch)]
        m = arr[6]; adv = arr[4]; mu = (adv * m).sum() / m.sum(); sd = np.sqrt((((adv - mu) * m) ** 2).sum() / m.sum()) + 1e-8
        arr[4] = (adv - mu) / sd * m
        n = arr[0].shape[0]
        for _ in range(epochs):
            idx = self.rng.permutation(n)
            for s in range(0, n, mb):
                j = idx[s:s + mb]
                l, g = ppo_loss_grad(self.p, *[jnp.asarray(a[j]) for a in arr], self.F, self.anchor, jnp.float32(self.lam))
                self.p, self.opt, _ = adam_step(self.p, g, self.opt, 3e-4, clip=0.5)
        self.p["logstd"] = jnp.clip(self.p["logstd"], -2.0, 0.5)

    def consolidate(self):
        if not self.batch:
            return
        arr = [np.stack(x) for x in zip(*self.batch)]
        Fn = fisher(self.p, jnp.asarray(arr[0]), jnp.asarray(arr[1]), jnp.asarray(arr[2]), jnp.asarray(arr[6]))
        tot = np.mean(np.concatenate([np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(Fn)])) + 1e-12
        Fn = tmap(lambda x: x / tot, Fn)
        self.F = tmap(lambda a, b: a + b, self.F, Fn); self.anchor = self.p; self.lam = self.cfg["ewc"]
        self.triggers.append((self.ep_count, len(self.triggers) + 1)); self.win = 0; self.ep_in_ctx = 0; self.base = None

    def n_params(self):
        return n_params(self.p)
