"""EXPLORATORY runner for the generative-world-model agent (development runs only; not used for reported results).  Usage: python run2.py METHOD SEED"""
import sys, time, pickle, os
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))   # twin.py, run.py
import numpy as np
import jax
from twin import Twin, STAGES, HELDOUT
from dreamer import Dreamer, obs_vec
from ppo_rec import RecurrentPPO

METHODS = {
    "B1": ("ppo", dict()),
    "B4": ("ppo", dict(ewc=1.0, tau=1.8, m=2)),
    "B2": ("wm", dict(replay="fifo", heads=False, ewc=0.0, kappa=0.0, novelty=False)),
    "B3": ("wm", dict(replay="reservoir", heads=False, ewc=0.0, kappa=0.0, novelty=False)),
    "P": ("wm", dict(replay="partition", heads=True, ewc=1.0, kappa=1.0, novelty=True)),
    "A1": ("wm", dict(replay="current", heads=True, ewc=1.0, kappa=1.0, novelty=True)),
    "A2": ("wm", dict(replay="partition", heads=True, ewc=0.0, kappa=1.0, novelty=True)),
    "A3": ("wm", dict(replay="reservoir", heads=False, ewc=1.0, kappa=1.0, novelty=True)),
    "A4": ("wm", dict(replay="partition", heads=True, ewc=1.0, kappa=0.0, novelty=True)),
    "A5": ("wm", dict(replay="partition", heads=True, ewc=1.0, kappa=1.0, novelty=True, imagination=False)),
}
SENS = {"tau1.5": ("tau", 1.5), "tau2.2": ("tau", 2.2), "m1": ("m", 1), "m3": ("m", 3),
        "lam0.3": ("ewc", 0.3), "lam3": ("ewc", 3.0), "H5": ("horizon", 5), "H30": ("horizon", 30)}
DEFAULT_ORDER, ALT_ORDER = [0, 1, 2, 3, 4], [2, 4, 1, 3, 0]
N_EP, N_EVAL, N_ZS = 50, 8, 10
EVAL_SEED, ZS_SEED = 10_000, 20_000


def parse(method):
    base, _, var = method.partition("-")
    kind, cfg = METHODS[base]; cfg = dict(cfg); order = DEFAULT_ORDER
    if var == "ord":
        order = ALT_ORDER
    elif var:
        k, v = SENS[var]; cfg[k] = v
    return base, kind, cfg, order


def make(kind, cfg, seed):
    return Dreamer(seed, cfg) if kind == "wm" else RecurrentPPO(seed, cfg)


def episode(agent, conf, env_rng, train=False, stage=-1, record=False, random_actions=None):
    env = Twin(conf, env_rng); gps, imu = env.reset(); o = obs_vec(env, gps, imu)
    agent.begin(env, o)
    R = C = 0.0; succ = False; path = [env.p.copy()]; rel = []; prev_u = None; done = False
    O = [o]; A = []
    wm = isinstance(agent, Dreamer)
    while not done:
        a = random_actions.uniform(-1, 1, 2) if random_actions is not None else agent.act()
        if wm and record and random_actions is None:
            if prev_u is not None and agent.t >= 1:
                rel.append((prev_u, float(agent.surprise_last), 0.0))
            prev_u = agent.last_u
        (gps, imu), r, c, done, succ = env.step(a); o = obs_vec(env, gps, imu)
        agent.observe(a, o, r, c, done, succ)
        R += r; C += c; path.append(env.p.copy()); O.append(o); A.append(np.clip(a, -1, 1))
    lat = list(agent.lat)
    if train:
        agent.end_episode(stage)
    out = dict(R=R, C=C, S=float(succ), steps=env.t, lat=lat)
    if record:
        out.update(path=np.array(path), hz=env.hz.copy(), hz_r=env.c["hz_r"], g=env.g.copy(), rel=rel,
                   O=np.array(O), A=np.array(A), ctx=getattr(agent, "cur", 0))
    return out


def evaluate(agent, conf, seed, n, record=False):
    agent.frozen = True
    rng = np.random.default_rng(seed)
    res = [episode(agent, conf, rng, record=record) for _ in range(n)]
    agent.frozen = False
    return res


def to_np(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x), tree)


def run(method, seed):
    base, kind, cfg, order = parse(method); t0 = time.time()
    fresh = make(kind, cfg, seed)
    b0 = [np.mean([e["R"] for e in evaluate(fresh, STAGES[j], EVAL_SEED + j, N_EVAL)]) for j in range(5)]
    agent = make(kind, cfg, seed); rnd = np.random.default_rng(seed + 7)
    log = dict(method=method, base=base, seed=seed, order=order, cfg=cfg, b0=b0, train=[],
               retention=np.full((5, 5), np.nan), ret_S=np.full((5, 5), np.nan), ret_C=np.full((5, 5), np.nan),
               comp=[], heads=[], zs={}, zs_fixed={})
    for kpos, k in enumerate(order):
        env_rng = np.random.default_rng(seed * 1000 + k)
        for ep in range(N_EP):
            warm = kind == "wm" and kpos == 0 and ep < 5
            e = episode(agent, STAGES[k], env_rng, train=True, stage=k, random_actions=rnd if warm else None)
            if kind == "wm" and kpos == 0 and ep == 4:
                agent.pretrain(200)
            log["train"].append((k, ep, e["R"], e["C"], e["S"]))
            if kind == "wm":
                log["comp"].append(agent.composition()); log["heads"].append(agent.n_ctx)
        last = kpos == 4
        for j in range(5):
            res = evaluate(agent, STAGES[j], EVAL_SEED + j, N_EVAL, record=last)
            log["retention"][kpos, j] = np.mean([r["R"] for r in res])
            log["ret_S"][kpos, j] = np.mean([r["S"] for r in res]); log["ret_C"][kpos, j] = np.mean([r["C"] for r in res])
            if last:
                log.setdefault("final_eval", {})[j] = res
        print(method, seed, "stage", k, "done", round(time.time() - t0), "s", flush=True)
    lat = []
    for i, (name, conf) in enumerate(HELDOUT.items()):
        res = evaluate(agent, conf, ZS_SEED + i, N_ZS, record=True)
        lat += [x for r in res for x in r["lat"]]
        log["zs"][name] = res
    log["latency_ms"] = 1000 * float(np.mean(lat))
    if kind == "wm" and cfg["heads"]:
        agent.fixed_head = agent.head_for(agent.ctx)
        for i, (name, conf) in enumerate(HELDOUT.items()):
            log["zs_fixed"][name] = evaluate(agent, conf, ZS_SEED + i, N_ZS)
        agent.fixed_head = None
    log["triggers"] = agent.triggers; log["n_params"] = agent.n_params()
    if kind == "wm":
        log["nov"] = agent.nov_hist; log["model"] = to_np(agent.wm); log["n_ctx"] = agent.n_ctx
    log["wall"] = time.time() - t0
    return log


if __name__ == "__main__":
    method, seed = sys.argv[1], int(sys.argv[2])
    os.makedirs("logs", exist_ok=True)
    if method == "REF":
        import run as old
        pickle.dump(old.references(), open("logs/ref.pkl", "wb")); print("ref done")
    else:
        pickle.dump(run(method, seed), open(f"logs/{method}_{seed}.pkl", "wb"))
