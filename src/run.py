"""Pilot experiment runner.
Usage: python run.py METHOD SEED
METHOD: B1 (PPO), B2, B3, P, A1-A4, sensitivity variants P-tau1.5, P-tau2.2, P-m1, P-m3, P-lam0.3, P-lam3,
        alternative task order P-ord, B2-ord, or REF (reference returns)."""
import sys, time, pickle, os
import numpy as np
from twin import Twin, Estimator, STAGES, HELDOUT
from agents import WMAgent, PPOAgent, OracleAgent, RandomAgent

METHODS = {
    "B2": dict(replay="fifo", heads=False, ewc=0.0, kappa=0.0, novelty=False),
    "B3": dict(replay="reservoir", heads=False, ewc=0.0, kappa=0.0, novelty=False),
    "P": dict(replay="partition", heads=True, ewc=1.0, kappa=1.0, novelty=True, tau=1.8, m=2),
    "A1": dict(replay="current", heads=True, ewc=1.0, kappa=1.0, novelty=True),     # no replay of old contexts
    "A2": dict(replay="partition", heads=True, ewc=0.0, kappa=1.0, novelty=True),   # no consolidation
    "A3": dict(replay="reservoir", heads=False, ewc=1.0, kappa=1.0, novelty=True),  # no context inference
    "A4": dict(replay="partition", heads=True, ewc=1.0, kappa=0.0, novelty=True),   # no uncertainty gate
}
SENS = {"tau1.5": ("tau", 1.5), "tau2.2": ("tau", 2.2), "m1": ("m", 1), "m3": ("m", 3),
        "lam0.3": ("ewc", 0.3), "lam3": ("ewc", 3.0)}
DEFAULT_ORDER = [0, 1, 2, 3, 4]
ALT_ORDER = [2, 4, 1, 3, 0]
N_EP, N_EVAL, N_ZS = 50, 8, 10
EVAL_SEED, ZS_SEED = 10_000, 20_000
YS = np.array([0.1, 0.1, 0.3, 0.3])


def parse(method):
    base, _, var = method.partition("-")
    order = DEFAULT_ORDER
    cfg = dict(METHODS[base]) if base in METHODS else None
    if var == "ord":
        order = ALT_ORDER
    elif var:
        k, v = SENS[var]; cfg[k] = v
    return base, cfg, order


def episode(agent, conf, env_rng, train=False, stage=-1, record=False):
    env = Twin(conf, env_rng); gps, imu = env.reset()
    est = Estimator(); x = est.reset(gps, imu); agent.begin(env)
    wm = isinstance(agent, WMAgent); ppo = isinstance(agent, PPOAgent)
    R = C = 0.0; succ = False; path = [env.p.copy()]; rel = []
    done = False
    while not done:
        a = agent.act(x)
        (gps, imu), r, c, done, succ = env.step(a)
        x2 = est.update(gps, imu)
        if wm:
            if record:
                D = agent.pred(np.concatenate([x, a])[None], agent.act_head)
                u = float((D / YS).std(0).mean())
                err = float(np.mean(((D.mean(0)[0] - (x2 - x)) / YS) ** 2))
                rel.append((u, err, c))
            agent.observe(x, a, x2, stage)
        if ppo:
            agent.gps_mask = 0.0 if gps is None else 1.0
            if train: agent.record(r)
        R += r; C += c; x = x2; path.append(env.p.copy())
    lat = list(getattr(agent, "lat", []))
    if train:
        agent.end_episode()
    out = dict(R=R, C=C, S=float(succ), steps=env.t, lat=lat)
    if record:
        out.update(path=np.array(path), hz=env.hz.copy(), hz_r=env.c["hz_r"], g=env.g.copy(), rel=rel,
                   traj=[(t[0], t[1], t[2]) for t in agent.ep_trans] if wm else None)
    return out


def evaluate(agent, conf, seed, n, record=False):
    agent.frozen = True
    rng = np.random.default_rng(seed)
    res = [episode(agent, conf, rng, record=record) for _ in range(n)]
    agent.frozen = False
    return res


def references():
    """R_rand and R_ref (oracle MPC with true dynamics) on the fixed evaluation layouts."""
    out = {}
    for name, conf, seed, n in [(f"S{j}", STAGES[j], EVAL_SEED + j, N_EVAL) for j in range(5)] + \
                               [(k, v, ZS_SEED + i, N_ZS) for i, (k, v) in enumerate(HELDOUT.items())]:
        o = evaluate(OracleAgent(np.random.default_rng(1)), conf, seed, n)
        r = evaluate(RandomAgent(np.random.default_rng(2)), conf, seed, n)
        out[name] = dict(ref=np.mean([e["R"] for e in o]), rand=np.mean([e["R"] for e in r]),
                         ref_S=np.mean([e["S"] for e in o]), ref_C=np.mean([e["C"] for e in o]),
                         rand_S=np.mean([e["S"] for e in r]))
    return out


def make_agent(base, cfg, seed):
    rng = np.random.default_rng(seed)
    return PPOAgent(rng) if base == "B1" else WMAgent(rng, cfg)


def run(method, seed):
    base, cfg, order = parse(method)
    t0 = time.time()
    # reference: zero-shot return of the untrained agent on every stage (forward-transfer baseline b_j)
    fresh = make_agent(base, cfg, seed)
    b0 = [np.mean([e["R"] for e in evaluate(fresh, STAGES[j], EVAL_SEED + j, N_EVAL)]) for j in range(5)]
    agent = make_agent(base, cfg, seed)
    rng = np.random.default_rng(seed + 7)
    log = dict(method=method, base=base, seed=seed, order=order, cfg=cfg, b0=b0, train=[],
               retention=np.full((5, 5), np.nan), ret_S=np.full((5, 5), np.nan), ret_C=np.full((5, 5), np.nan),
               comp=[], heads=[], zs={}, zs_fixed={})
    for kpos, k in enumerate(order):
        env_rng = np.random.default_rng(seed * 1000 + k)
        for ep in range(N_EP):
            if base != "B1" and kpos == 0 and ep < 5:
                # initial exploration episodes with random actions (counted in the budget)
                rnd = RandomAgent(rng); env = Twin(STAGES[k], env_rng); gps, imu = env.reset()
                est = Estimator(); x = est.reset(gps, imu); agent.begin(env); done = False; R = 0.0
                while not done:
                    a = rnd.act(x); (gps, imu), r, c, done, s = env.step(a); x2 = est.update(gps, imu)
                    agent.observe(x, a, x2, k); x = x2; R += r
                agent.end_episode(); e = dict(R=R, C=0.0, S=0.0)
            else:
                e = episode(agent, STAGES[k], env_rng, train=True, stage=k)
            log["train"].append((k, ep, e["R"], e["C"], e["S"]))
            if base != "B1":
                log["comp"].append(agent.composition()); log["heads"].append(agent.m.n_heads)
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
    if base != "B1" and cfg["heads"]:
        agent.fixed_head = agent.head_for(agent.ctx)     # no test-time head selection
        for i, (name, conf) in enumerate(HELDOUT.items()):
            log["zs_fixed"][name] = evaluate(agent, conf, ZS_SEED + i, N_ZS)
        agent.fixed_head = None
    if base != "B1":
        log["triggers"] = agent.triggers; log["nov"] = agent.nov_hist; log["n_params"] = agent.m.n_params()
        log["model"] = agent.m.p
    else:
        log["n_params"] = int(sum(v.size for v in agent.pi.p.values()) + sum(v.size for v in agent.vf.p.values()))
    log["wall"] = time.time() - t0
    return log


if __name__ == "__main__":
    method, seed = sys.argv[1], int(sys.argv[2])
    os.makedirs("logs", exist_ok=True)
    if method == "REF":
        pickle.dump(references(), open("logs/ref.pkl", "wb")); print("ref done")
    else:
        pickle.dump(run(method, seed), open(f"logs/{method}_{seed}.pkl", "wb"))
