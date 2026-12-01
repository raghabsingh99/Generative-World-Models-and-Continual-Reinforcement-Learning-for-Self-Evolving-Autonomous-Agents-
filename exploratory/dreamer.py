"""EXPLORATORY (not used for any reported result). Generative latent world model (RSSM) + actor-critic trained in imagination, with continual-learning mechanisms.

World model (Eqs. 2-3): h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}, c]); prior p(z_t | h_t, c); posterior q(z_t | h_t, e(o_t));
decoders for observation, reward, continuation and safety cost; KL with free nats and balancing.
Actor-critic (Eq. 6): trained on imagined latent rollouts with lambda-returns of r_hat - eta*c_hat - kappa*u.
Continual layer (Sec. IV-E/F): novelty score (5) from latent prediction error and ensemble disagreement; context embeddings c
(one per committed context), context-partitioned replay, online EWC on world-model parameters, uncertainty fallback."""
import time
import numpy as np
import jax
import jax.numpy as jnp
from functools import partial
from jnn import mlp_init, mlp, gru_init, gru, adam_init, adam_step, tmap, n_params

OBS, ACT, HD, ZD, HID, NE, CD, MAXC, TMAX = 10, 2, 64, 32, 64, 5, 4, 6, 40
import os
FREE_NATS, KL_BAL, GAMMA, LAMBDA = 1.0, 0.8, 0.99, 0.95
ETA = float(os.environ.get('ETA', 1.0)); ALR = float(os.environ.get('ALR', 3e-4)); ENT = float(os.environ.get('ENT', 3e-4))
CAP_EPISODES = 75              # 3,000 transitions at 40 steps


def obs_vec(env, gps, imu):
    m = 0.0 if gps is None else 1.0
    g = np.zeros(2) if gps is None else gps
    return np.concatenate([g * m, [m], imu, env.g, env.hz, [env.c["hz_r"]]]).astype(np.float32)


def init_params(key):
    k = jax.random.split(key, 12)
    wm = {"enc": mlp_init(k[0], [OBS, HID, HID]), "gru": gru_init(k[1], ZD + ACT + CD, HD),
          "prior": mlp_init(k[2], [HD + CD, HID, 2 * ZD]), "post": mlp_init(k[3], [HD + HID, HID, 2 * ZD]),
          "dec": mlp_init(k[4], [HD + ZD, HID, HID, OBS]), "rew": mlp_init(k[5], [HD + ZD, HID, 1]),
          "cost": mlp_init(k[6], [HD + ZD, HID, 1]), "cont": mlp_init(k[7], [HD + ZD, HID, 1]),
          "ctx": jax.random.normal(k[8], (MAXC, CD)) * 0.1}
    ens = [mlp_init(kk, [HD + ZD + ACT, HID, HID]) for kk in jax.random.split(k[9], NE)]
    wm["cost"][-1]["b"] = jnp.full((1,), -4.0); wm["cont"][-1]["b"] = jnp.full((1,), 4.0)
    actor = mlp_init(k[10], [HD + ZD, HID, HID, 2 * ACT], out_scale=0.1)
    critic = mlp_init(k[11], [HD + ZD, HID, HID, 1])
    return wm, ens, actor, critic


def stats(x):
    mu, s = jnp.split(x, 2, -1)
    return mu, jax.nn.softplus(s) + 0.1


def kl_gauss(m1, s1, m2, s2):
    return jnp.sum(jnp.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5, -1)


def obs_step(wm, h, z, a_prev, o, cvec, key, sample=True):
    h = gru(wm["gru"], h, jnp.concatenate([z, a_prev, cvec], -1))
    pm, ps = stats(mlp(wm["prior"], jnp.concatenate([h, cvec], -1)))
    e = mlp(wm["enc"], o)
    qm, qs = stats(mlp(wm["post"], jnp.concatenate([h, e], -1)))
    z = qm + qs * jax.random.normal(key, qm.shape) if sample else qm
    return h, z, kl_gauss(qm, qs, pm, ps), (qm, qs, pm, ps, e)


def img_step(wm, h, z, a, cvec, key):
    h = gru(wm["gru"], h, jnp.concatenate([z, a, cvec], -1))
    pm, ps = stats(mlp(wm["prior"], jnp.concatenate([h, cvec], -1)))
    return h, pm + ps * jax.random.normal(key, pm.shape)


def policy(actor, s, key, sample=True):
    m, sd = stats(mlp(actor, s)); sd = sd * 0.5
    pre = m + sd * jax.random.normal(key, m.shape) if sample else m
    ent = jnp.sum(jnp.log(sd), -1)
    return jnp.tanh(pre), ent


def ens_disagree(ens, s, a):
    x = jnp.concatenate([s, a], -1)
    preds = jnp.stack([mlp(p, x) for p in ens])
    return jnp.mean(jnp.var(preds, 0), -1)


# ---------------- world model loss over a batch of episodes ----------------
def observe_seq(wm, O, Aprev, C, key):
    """O (B,T+1,OBS), Aprev (B,T+1,ACT), C (B,) context ids -> features, KL terms, embeddings."""
    B = O.shape[0]; cvec = wm["ctx"][C]
    keys = jax.random.split(key, O.shape[1])

    def f(carry, inp):
        h, z = carry; o, ap, k = inp
        h, z, kl, (qm, qs, pm, ps, e) = obs_step(wm, h, z, ap, o, cvec, k)
        return (h, z), (h, z, qm, qs, pm, ps, e)
    _, out = jax.lax.scan(f, (jnp.zeros((B, HD)), jnp.zeros((B, ZD))),
                          (jnp.swapaxes(O, 0, 1), jnp.swapaxes(Aprev, 0, 1), keys))
    return [jnp.swapaxes(x, 0, 1) for x in out]


def wm_loss(wm, batch, key, ewc):
    O, Ap, R, Cst, Cn, M, C = batch["O"], batch["Ap"], batch["R"], batch["Cst"], batch["Cn"], batch["M"], batch["C"]
    h, z, qm, qs, pm, ps, e = observe_seq(wm, O, Ap, C, key)
    s = jnp.concatenate([h, z], -1)
    rec = jnp.sum((mlp(wm["dec"], s) - O) ** 2, -1)
    M1 = M.at[:, 0].set(0.0)                       # reward/cost/continue targets exist from step 1
    rl = (mlp(wm["rew"], s)[..., 0] - R) ** 2
    cl_logit = mlp(wm["cost"], s)[..., 0]; cl = jnp.logaddexp(0, cl_logit) - Cst * cl_logit
    co_logit = mlp(wm["cont"], s)[..., 0]; co = jnp.logaddexp(0, co_logit) - Cn * co_logit
    sg = jax.lax.stop_gradient
    kl = KL_BAL * kl_gauss(sg(qm), sg(qs), pm, ps) + (1 - KL_BAL) * kl_gauss(qm, qs, sg(pm), sg(ps))
    kl = jnp.maximum(kl, FREE_NATS)
    n = M.sum(); n1 = M1.sum()
    loss = (jnp.sum(rec * M) + jnp.sum(kl * M)) / n + (jnp.sum(rl * M1) + jnp.sum(cl * M1) + jnp.sum(co * M1)) / n1
    if ewc is not None:
        F, anchor, lam = ewc
        loss = loss + 0.5 * lam * sum(jnp.sum(f * (p - a) ** 2) for f, p, a in
                                      zip(jax.tree_util.tree_leaves(F), jax.tree_util.tree_leaves(wm), jax.tree_util.tree_leaves(anchor)))
    return loss, (s, e)


@partial(jax.jit, static_argnames=("use_ewc",))
def wm_update(wm, opt, batch, key, F, anchor, lam, use_ewc):
    (loss, (s, e)), g = jax.value_and_grad(wm_loss, has_aux=True)(wm, batch, key, (F, anchor, lam) if use_ewc else None)
    wm, opt, _ = adam_step(wm, g, opt, 2e-3)
    return wm, opt, loss, jax.lax.stop_gradient(s), jax.lax.stop_gradient(e)


@jax.jit
def wm_grad_sq(wm, batch, key):
    g = jax.grad(lambda p: wm_loss(p, batch, key, None)[0])(wm)
    return tmap(lambda x: x ** 2, g)


@jax.jit
def ens_update(ens, opt, s, Aseq, e, M):
    """s (B,T+1,F) features, Aseq (B,T,ACT) actions, e (B,T+1,HID) embeddings: predict e_{t+1}."""
    def loss(ens):
        x = jnp.concatenate([s[:, :-1], Aseq], -1)
        tgt = e[:, 1:]; m = M[:, 1:]
        return sum(jnp.sum(jnp.mean((mlp(p, x) - tgt) ** 2, -1) * m) for p in ens) / (m.sum() * NE)
    l, g = jax.value_and_grad(loss)(ens)
    ens, opt, _ = adam_step(ens, g, opt, 6e-4)
    return ens, opt, l


@partial(jax.jit, static_argnames=("horizon",))
def ac_update(actor, critic, critic_t, aopt, copt, wm, ens, s0, c0, w0, key, kappa, u_base, horizon):
    """Imagine `horizon` steps from start states s0 (N,F) with context ids c0 (N,), weights w0 (N,)."""
    cvec = wm["ctx"][c0]

    def rollout(actor):
        keys = jax.random.split(key, 2 * horizon)

        def f(carry, k):
            s, = carry
            a, ent = policy(actor, s, k[0])
            u = jnp.maximum(0.0, ens_disagree(ens, s, a) / u_base - 1.0)     # penalize only above-baseline uncertainty
            h, z = img_step(wm, s[:, :HD], s[:, HD:], a, cvec, k[1])
            s2 = jnp.concatenate([h, z], -1)
            r = mlp(wm["rew"], s2)[..., 0] - ETA * jax.nn.sigmoid(mlp(wm["cost"], s2)[..., 0]) - kappa * u
            c = jax.nn.sigmoid(mlp(wm["cont"], s2)[..., 0])
            return (s2,), (s2, r, c, ent)
        _, (S, Rw, Cn, Ent) = jax.lax.scan(f, (s0,), keys.reshape(horizon, 2, -1))
        return S, Rw, Cn, Ent

    def lam_returns(S, Rw, Cn, critic):
        V = mlp(critic, S)[..., 0]          # V[t] = value of imagined state s_{t+1}
        last = V[-1]; out = []
        for t in reversed(range(horizon)):  # G_t = r_{t+1} + gamma c_{t+1} [(1-lambda) V(s_{t+1}) + lambda G_{t+1}]
            last = Rw[t] + GAMMA * Cn[t] * ((1 - LAMBDA) * V[t] + LAMBDA * last)
            out.append(last)
        return jnp.stack(out[::-1]), V

    def actor_loss(actor):
        S, Rw, Cn, Ent = rollout(actor)
        ret, _ = lam_returns(S, Rw, Cn, critic_t)
        disc = jax.lax.stop_gradient(jnp.cumprod(jnp.concatenate([jnp.ones((1,) + Cn.shape[1:]), GAMMA * Cn[:-1]], 0), 0))
        scale = jax.lax.stop_gradient(jnp.maximum(1.0, jnp.percentile(ret, 95) - jnp.percentile(ret, 5)))   # DreamerV3 return normalization
        return -jnp.sum(disc * ret / scale * w0) / (w0.sum() * horizon) - ENT * jnp.sum(Ent * w0) / (w0.sum() * horizon), (S, ret, disc)
    (la, (S, ret, disc)), ga = jax.value_and_grad(actor_loss, has_aux=True)(actor)
    S = jax.lax.stop_gradient(S); ret = jax.lax.stop_gradient(ret)
    S_in = jnp.concatenate([s0[None], S[:-1]], 0)

    def critic_loss(critic):
        V = mlp(critic, S_in)[..., 0]
        return jnp.sum(disc * (V - ret) ** 2 * w0) / (w0.sum() * horizon)
    lc, gc = jax.value_and_grad(critic_loss)(critic)
    actor, aopt, _ = adam_step(actor, ga, aopt, ALR)
    critic, copt, _ = adam_step(critic, gc, copt, 3e-4)
    critic_t = tmap(lambda t, c: 0.98 * t + 0.02 * c, critic_t, critic)      # slow target critic
    return actor, critic, critic_t, aopt, copt, la, lc


@jax.jit
def ac_update_real(actor, critic, aopt, copt, wm, s, A, R, Cn, M, key):
    """A5 ablation (no imagination): actor-critic on real replayed latent sequences (advantage actor-critic)."""
    s = jax.lax.stop_gradient(s)

    def critic_loss(critic):
        V = mlp(critic, s)[..., 0]
        T = A.shape[1]; last = V[:, -1]; rets = []
        for t in reversed(range(T)):
            last = R[:, t + 1] + GAMMA * Cn[:, t + 1] * ((1 - LAMBDA) * V[:, t + 1] + LAMBDA * last)
            rets.append(last)
        ret = jax.lax.stop_gradient(jnp.stack(rets[::-1], 1))
        m = M[:, 1:]
        return jnp.sum((V[:, :-1] - ret) ** 2 * m) / m.sum(), (ret, V)
    (lc, (ret, V)), gc = jax.value_and_grad(critic_loss, has_aux=True)(critic)
    adv = jax.lax.stop_gradient(ret - V[:, :-1]); m = M[:, 1:]

    def actor_loss(actor):
        mu, sd = stats(mlp(actor, s[:, :-1])); sd = sd * 0.5
        pre = jnp.arctanh(jnp.clip(A, -0.999, 0.999))
        lp = jnp.sum(-0.5 * ((pre - mu) / sd) ** 2 - jnp.log(sd), -1)
        return -jnp.sum(lp * adv * m) / m.sum() - 1e-3 * jnp.sum(jnp.sum(jnp.log(sd), -1) * m) / m.sum()
    la, ga = jax.value_and_grad(actor_loss)(actor)
    actor, aopt, _ = adam_step(actor, ga, aopt, 3e-4)
    critic, copt, _ = adam_step(critic, gc, copt, 3e-4)
    return actor, critic, aopt, copt, la, lc


@jax.jit
def act_step(wm, actor, ens, h, z, a_prev, o, cid, key, sample):
    """Online filtering + action, vectorized over all MAXC contexts (for test-time context inference)."""
    k1, k2 = jax.random.split(key)
    cvec = wm["ctx"]                                                    # (MAXC, CD)
    hh, zz, kl, _ = obs_step(wm, h, z, jnp.broadcast_to(a_prev, (MAXC, ACT)), jnp.broadcast_to(o, (MAXC, OBS)), cvec, k1, sample=False)
    s = jnp.concatenate([hh[cid], zz[cid]])
    a_s, _ = policy(actor, s[None], k2, sample=True)
    a_m, _ = policy(actor, s[None], k2, sample=False)
    a = jnp.where(sample, a_s[0], a_m[0])
    u = ens_disagree(ens, s[None], a[None])[0]
    return hh, zz, kl, a, u


@jax.jit
def score_seq(wm, ens, O, Ap, C, key):
    h, z, qm, qs, pm, ps, e = observe_seq(wm, O, Ap, C, key)
    s = jnp.concatenate([h, z], -1)[0]
    return kl_gauss(qm, qs, pm, ps)[0], ens_disagree(ens, s[:-1], Ap[0, 1:])


NSTART = 256
WM_UPD, AC_UPD = 15, 5


PLAN_H, PLAN_N, PLAN_ACT, PLAN_EL, PLAN_IT = 10, 64, 16, 8, 3


@jax.jit
def plan_step(wm, actor, critic, ens, s, cvec, mu0, key, kappa, u_base):
    """Imagination-based action selection (Sec. IV-F): CEM over action sequences in the learned latent model,
    seeded with actor proposals, scored by objective (6) with the critic as terminal value. Off by default."""
    def score(A, k):                                   # A (N, H, ACT)
        def f(carry, a_k):
            s, disc, tot = carry; a, kk = a_k
            u = jnp.maximum(0.0, ens_disagree(ens, s, a) / u_base - 1.0)
            h, z = img_step(wm, s[:, :HD], s[:, HD:], a, jnp.broadcast_to(cvec, (s.shape[0], CD)), kk)
            s2 = jnp.concatenate([h, z], -1)
            r = mlp(wm["rew"], s2)[..., 0] - ETA * jax.nn.sigmoid(mlp(wm["cost"], s2)[..., 0]) - kappa * u
            c = jax.nn.sigmoid(mlp(wm["cont"], s2)[..., 0])
            return (s2, disc * GAMMA * c, tot + disc * r), None
        N = A.shape[0]
        (sH, disc, tot), _ = jax.lax.scan(f, (jnp.broadcast_to(s, (N, s.shape[0])), jnp.ones(N), jnp.zeros(N)),
                                          (jnp.swapaxes(A, 0, 1), jax.random.split(k, PLAN_H)))
        return tot + disc * mlp(critic, sH)[..., 0]

    def actor_seqs(k):                                 # roll the actor forward in imagination to propose sequences
        def f(s, kk):
            k1, k2 = jax.random.split(kk)
            a, _ = policy(actor, s, k1)
            h, z = img_step(wm, s[:, :HD], s[:, HD:], a, jnp.broadcast_to(cvec, (s.shape[0], CD)), k2)
            return jnp.concatenate([h, z], -1), a
        _, A = jax.lax.scan(f, jnp.broadcast_to(s, (PLAN_ACT, s.shape[0])), jax.random.split(k, PLAN_H))
        return jnp.swapaxes(A, 0, 1)

    keys = jax.random.split(key, 2 * PLAN_IT + 1)
    mu, sd = mu0, jnp.full((PLAN_H, ACT), 0.5)
    prop = actor_seqs(keys[0])
    for it in range(PLAN_IT):
        G = jnp.clip(mu + sd * jax.random.normal(keys[2 * it + 1], (PLAN_N - PLAN_ACT, PLAN_H, ACT)), -1, 1)
        A = jnp.concatenate([prop, G], 0)
        sc = score(A, keys[2 * it + 2])
        el = A[jnp.argsort(-sc)[:PLAN_EL]]
        mu, sd = el.mean(0), el.std(0) + 0.05
    return mu


class Dreamer:
    """cfg keys: replay (fifo|reservoir|partition|current), heads, ewc, kappa, novelty, tau, m, horizon, imagination"""
    def __init__(self, seed, cfg):
        self.cfg = dict(cfg); self.rng = np.random.default_rng(seed + 11)
        self.key = jax.random.PRNGKey(seed)
        self.wm, self.ens, self.actor, self.critic = init_params(self._k())
        self.wopt, self.eopt = adam_init(self.wm), adam_init(self.ens)
        self.aopt, self.copt = adam_init(self.actor), adam_init(self.critic); self.critic_t = self.critic
        self.buf = [[]]; self.seen = [0]; self.ctx = 0
        self.F = tmap(jnp.zeros_like, self.wm); self.anchor = self.wm; self.lam = 0.0; self.use_ewc = False
        self.tau = cfg.get("tau", 1.8); self.m_win = cfg.get("m", 2); self.H = cfg.get("horizon", 15)
        self.frozen = False; self.fixed_head = None
        self.nov_hist = []; self.win_above = 0; self.ep_in_ctx = 0
        self.base_err = self.base_dis = None; self.u_base = 1.0; self.ctx_hist = []
        self.triggers = []; self.ep_count = 0; self.lat = []

    def _k(self):
        self.key, k = jax.random.split(self.key); return k

    def head_for(self, i):
        return min(i, MAXC - 1) if self.cfg["heads"] else 0

    @property
    def n_ctx(self):
        return len(self.buf) if self.cfg["heads"] else 1

    # ---------- acting ----------
    def begin(self, env, o0):
        self.env = env
        self.h = jnp.zeros((MAXC, HD)); self.z = jnp.zeros((MAXC, ZD)); self.a_prev = jnp.zeros(ACT)
        self.surprise = np.zeros(MAXC); self.t = 0; self.lat = []; self.plan_mu = jnp.zeros((PLAN_H, ACT))
        self.ep = dict(O=[o0], A=[], R=[], Cst=[], Cn=[])
        self.cur = self.head_for(self.ctx); self.o = o0

    def choose_ctx(self):
        if not self.frozen or not self.cfg["heads"]:
            return self.head_for(self.ctx)
        if self.fixed_head is not None:
            return self.fixed_head
        if self.t < 2:
            return self.head_for(self.ctx)
        s = self.surprise[:self.n_ctx]
        return int(np.argmin(s))

    def act(self):
        t0 = time.perf_counter()
        cid = self.choose_ctx(); self.cur = cid
        hh, zz, kl, a, u = act_step(self.wm, self.actor, self.ens, self.h, self.z, self.a_prev, jnp.asarray(self.o),
                                    cid, self._k(), not self.frozen)
        self.h, self.z = hh, zz
        if self.t > 0:
            kln = np.asarray(kl); self.surprise += kln; self.surprise_last = float(kln[cid])
        a = np.asarray(a, dtype=np.float64)
        if self.cfg.get("planner", False):
            sv = jnp.concatenate([hh[cid], zz[cid]])
            mu = plan_step(self.wm, self.actor, self.critic, self.ens, sv, self.wm["ctx"][cid], self.plan_mu, self._k(),
                           jnp.float32(self.cfg["kappa"]), jnp.float32(self.u_base))
            mu = np.asarray(mu); self.plan_mu = jnp.asarray(np.concatenate([mu[1:], np.zeros((1, ACT))]), jnp.float32)
            a = mu[0].astype(np.float64)
            if not self.frozen:
                a = np.clip(a + 0.1 * self.rng.normal(size=ACT), -1, 1)
        self.fb_steps = getattr(self, "fb_steps", 0); self.all_steps = getattr(self, "all_steps", 0) + 1
        if self.cfg["kappa"] > 0 and self.cfg.get("fallback", True) and self.base_dis is not None and float(u) > 3.0 * self.u_base:
            a = 0.5 * a                                          # safety fallback: slow down
            self.fb_steps += 1
        self.last_u = float(u)
        self.lat.append(time.perf_counter() - t0)
        return a

    def observe(self, a, o2, r, c, done, success):
        self.a_prev = jnp.asarray(a, jnp.float32); self.o = o2; self.t += 1
        e = self.ep; e["O"].append(o2); e["A"].append(a); e["R"].append(r); e["Cst"].append(c); e["Cn"].append(0.0 if success else 1.0)

    # ---------- replay ----------
    def pack(self, ep, cid):
        T = len(ep["A"]); O = np.zeros((TMAX + 1, OBS), np.float32); Ap = np.zeros((TMAX + 1, ACT), np.float32)
        R = np.zeros(TMAX + 1, np.float32); Cst = np.zeros(TMAX + 1, np.float32); Cn = np.ones(TMAX + 1, np.float32)
        M = np.zeros(TMAX + 1, np.float32)
        O[:T + 1] = np.array(ep["O"]); Ap[1:T + 1] = np.array(ep["A"]); R[1:T + 1] = ep["R"]
        Cst[1:T + 1] = ep["Cst"]; Cn[1:T + 1] = ep["Cn"]; M[:T + 1] = 1.0
        return dict(O=O, Ap=Ap, R=R, Cst=Cst, Cn=Cn, M=M, C=cid, stage=ep.get("stage", -1))

    def insert(self, rec):
        mode = self.cfg["replay"]
        if mode in ("fifo", "reservoir"):
            b = self.buf[0]; self.seen[0] += 1
            if mode == "fifo":
                b.append(rec)
                if len(b) > CAP_EPISODES: b.pop(0)
            elif len(b) < CAP_EPISODES: b.append(rec)
            else:
                j = self.rng.integers(self.seen[0])
                if j < CAP_EPISODES: b[j] = rec
        else:
            c = self.ctx; b = self.buf[c]; self.seen[c] += 1
            cap = CAP_EPISODES // len(self.buf) if mode == "partition" else CAP_EPISODES
            if len(b) < cap: b.append(rec)
            else:
                j = self.rng.integers(self.seen[c])
                if j < cap: b[j] = rec

    def new_partition(self):
        self.buf.append([]); self.seen.append(0)
        if self.cfg["replay"] == "partition":
            cap = CAP_EPISODES // len(self.buf)
            for i in range(len(self.buf) - 1):
                if len(self.buf[i]) > cap:
                    idx = self.rng.choice(len(self.buf[i]), cap, replace=False)
                    self.buf[i] = [self.buf[i][k] for k in idx]
        elif self.cfg["replay"] == "current":
            for i in range(len(self.buf) - 1):
                self.buf[i] = []

    def sample(self, B=16):
        mode = self.cfg["replay"]
        if mode in ("fifo", "reservoir"):
            parts = [0] * B
        elif mode == "current":
            parts = [self.ctx] * B
        else:
            old = [i for i, p in enumerate(self.buf) if len(p) > 0 and i != self.ctx]
            parts = [self.ctx] * (B // 2) + [old[self.rng.integers(len(old))] for _ in range(B - B // 2)] if old else [self.ctx] * B
        recs = [self.buf[p][self.rng.integers(len(self.buf[p]))] for p in parts]
        batch = {k: jnp.asarray(np.stack([r[k] for r in recs])) for k in ["O", "Ap", "R", "Cst", "Cn", "M"]}
        batch["C"] = jnp.asarray(np.array([self.head_for(r["C"]) for r in recs], np.int32))
        return batch

    # ---------- learning ----------
    def episode_scores(self, rec):
        kl, u = score_seq(self.wm, self.ens, jnp.asarray(rec["O"][None]), jnp.asarray(rec["Ap"][None]),
                          jnp.asarray([self.head_for(self.ctx)], jnp.int32), self._k())
        kl = np.asarray(kl); u = np.asarray(u)
        n = int(rec["M"].sum())
        return float(np.mean(kl[1:n])), float(np.mean(u[:n - 1]))

    def pretrain(self, n=200):
        for _ in range(n):
            self.train_step(ac=False)

    def end_episode(self, stage, n_updates=None):
        rec = self.pack(self.ep, self.head_for(self.ctx)); rec["stage"] = stage
        err, dis = self.episode_scores(rec)
        score = None
        if self.base_err is not None:
            score = 0.5 * dis / self.base_dis + 0.5 * err / self.base_err
        self.nov_hist.append((self.ep_count, err, dis, score))
        self.ep_in_ctx += 1
        flagged = score is not None and score > self.tau
        if not flagged:
            self.ctx_hist.append((err, dis))
        if len(self.ctx_hist) >= 8:          # rolling per-context baseline: median of the last 10 unflagged windows
            recent = np.array(self.ctx_hist[-10:])
            self.base_err = float(np.median(recent[:, 0])) + 1e-6
            self.base_dis = float(np.median(recent[:, 1])) + 1e-6
            self.u_base = self.base_dis
        if self.cfg["novelty"] and score is not None:
            self.win_above = self.win_above + 1 if flagged else 0
            if self.win_above >= self.m_win:
                self.commit_context()
                rec["C"] = self.head_for(self.ctx)
        self.insert(rec)
        for i in range(WM_UPD):
            self.train_step(ac=(i % (WM_UPD // AC_UPD) == 0))
        self.ep_count += 1

    def train_step(self, ac=True):
        b = self.sample()
        self.wm, self.wopt, l, s, e = wm_update(self.wm, self.wopt, b, self._k(), self.F, self.anchor,
                                               jnp.float32(self.lam), self.use_ewc)
        self.ens, self.eopt, _ = ens_update(self.ens, self.eopt, s, b["Ap"][:, 1:], e, b["M"])
        if not ac:
            return
        if self.cfg.get("imagination", True):
            N = s.shape[0] * s.shape[1]
            Mf = np.asarray(b["M"]).reshape(N); valid = np.flatnonzero(Mf)
            idx = jnp.asarray(self.rng.choice(valid, NSTART, replace=len(valid) < NSTART))
            s0 = s.reshape(N, -1)[idx]; w0 = jnp.ones(NSTART); c0 = jnp.repeat(b["C"], s.shape[1])[idx]
            self.actor, self.critic, self.critic_t, self.aopt, self.copt, _, _ = ac_update(
                self.actor, self.critic, self.critic_t, self.aopt, self.copt, self.wm, self.ens, s0, c0, w0, self._k(),
                jnp.float32(self.cfg["kappa"]), jnp.float32(self.u_base), self.H)
        else:
            self.actor, self.critic, self.aopt, self.copt, _, _ = ac_update_real(
                self.actor, self.critic, self.aopt, self.copt, self.wm, s, b["Ap"][:, 1:], b["R"], b["Cn"], b["M"], self._k())

    def commit_context(self):
        if self.cfg["ewc"] > 0:
            Fn = None
            for _ in range(8):
                g2 = wm_grad_sq(self.wm, self.sample(), self._k())
                Fn = g2 if Fn is None else tmap(lambda a, b: a + b, Fn, g2)
            tot = np.mean(np.concatenate([np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(Fn)])) + 1e-12
            Fn = tmap(lambda x: x / tot, Fn)                     # diagonal Fisher rescaled to unit mean
            self.F = tmap(lambda a, b: a + b, self.F, Fn) if self.use_ewc else Fn
            self.anchor = self.wm; self.lam = self.cfg["ewc"]; self.use_ewc = True
        old = self.head_for(self.ctx)
        self.new_partition(); self.ctx = len(self.buf) - 1
        if self.cfg["heads"] and self.ctx < MAXC:
            self.wm = dict(self.wm); self.wm["ctx"] = self.wm["ctx"].at[self.ctx].set(self.wm["ctx"][old])
        self.triggers.append((self.ep_count, self.ctx))
        self.win_above = 0; self.ep_in_ctx = 0; self.base_err = self.base_dis = None; self.ctx_hist = []

    def composition(self):
        cnt = np.zeros(5)
        for p in self.buf:
            for r in p:
                cnt[r["stage"]] += r["M"].sum() - 1
        return cnt

    def n_params(self):
        return n_params(self.wm) + n_params(self.ens) + n_params(self.actor) + n_params(self.critic)
