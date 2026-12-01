"""Simplified 2-D open-world digital twin: point-mass rover with parameterized
terrain, sensing and task conditions. Ground truth is available for evaluation only."""
import numpy as np

DT = 0.1
T_MAX = 40
BASE = dict(gain=3.0, drag=0.3, slope=(0.0, 0.0), gps_noise=0.01, gps_drop=0.0,
            imu_bias=(0.0, 0.0), task="A", hz_r=0.25)

STAGES = [
    dict(),                                                  # 0 flat terrain, nominal sensors
    dict(gain=1.2, drag=0.1, slope=(0.0, -0.8)),             # 1 slope + low friction
    dict(gps_noise=0.12),                                    # 2 fog / low light -> noisy localization
    dict(gps_drop=0.7),                                      # 3 intermittent GPS loss
    dict(gain=2.0, drag=0.3, task="B", hz_r=0.3),            # 4 payload + new goal layout
]
STAGE_NAMES = ["Flat", "Slope", "Fog", "GPS loss", "New task"]

HELDOUT = {
    "Terrain": dict(gain=1.6, drag=0.08, slope=(0.0, -1.2)),          # steeper, lower friction
    "Visual": dict(gps_noise=0.12, hz_r=0.35),                          # fog + larger obstacle
    "Sensor": dict(gps_drop=0.7, imu_bias=(0.1, -0.1)),                 # GPS loss + IMU drift
    "Task": dict(task="B", gps_drop=0.7),                               # new task under prior fault
    "Compositional": dict(gain=1.2, drag=0.1, slope=(0.6, 0.0), gps_drop=0.7, task="B"),
}


def cfg(over):
    c = dict(BASE); c.update(over); return c


class Twin:
    def __init__(self, conf, rng):
        self.c = cfg(conf); self.rng = rng

    def reset(self):
        r = self.rng
        if self.c["task"] == "A":
            s = np.array([-0.8, r.uniform(-0.3, 0.3)]); g = np.array([0.8, r.uniform(-0.3, 0.3)])
        else:
            s = np.array([r.uniform(-0.3, 0.3), -0.8]); g = np.array([r.uniform(-0.3, 0.3), 0.8])
        self.p, self.v, self.g = s.copy(), np.zeros(2), g
        self.hz = (s + g) / 2 + r.uniform(-0.08, 0.08, 2)
        self.t = 0
        return self._obs(force_gps=True)

    def _obs(self, force_gps=False):
        c, r = self.c, self.rng
        has = force_gps or r.random() >= c["gps_drop"]
        gps = self.p + r.normal(0, c["gps_noise"], 2) if has else None
        imu = self.v + r.normal(0, 0.01, 2) + np.array(c["imu_bias"])
        return gps, imu

    def step(self, a):
        c = self.c
        a = np.clip(a, -1, 1)
        d0 = np.linalg.norm(self.p - self.g)
        self.v = (1 - c["drag"]) * self.v + DT * (c["gain"] * a + np.array(c["slope"]))
        self.p = self.p + DT * self.v
        for i in range(2):
            if abs(self.p[i]) > 1.2:
                self.p[i] = np.sign(self.p[i]) * 1.2; self.v[i] = 0.0
        d1 = np.linalg.norm(self.p - self.g)
        r = 10 * (d0 - d1)
        cost = float(np.linalg.norm(self.p - self.hz) < c["hz_r"])
        self.t += 1
        success = d1 < 0.1
        if success:
            r += 5.0
        done = success or self.t >= T_MAX
        return self._obs(), r, cost, done, success

    # true dynamics for the oracle planner (vectorized over candidates)
    def true_rollout(self, p, v, A):
        c = self.c; P = []
        p = np.repeat(p[None], A.shape[0], 0); v = np.repeat(v[None], A.shape[0], 0)
        for h in range(A.shape[1]):
            v = (1 - c["drag"]) * v + DT * (c["gain"] * np.clip(A[:, h], -1, 1) + np.array(c["slope"]))
            p = np.clip(p + DT * v, -1.2, 1.2); P.append(p)
        return np.stack(P, 1)


class Estimator:
    """Fixed complementary filter (the 'encoder'): fuses GPS with IMU dead-reckoning."""
    def reset(self, gps, imu):
        self.p = gps.copy(); self.v = imu.copy(); return self.x()

    def update(self, gps, imu):
        pred = self.p + DT * imu
        self.p = pred if gps is None else 0.5 * gps + 0.5 * pred
        self.v = imu.copy(); return self.x()

    def x(self):
        return np.concatenate([self.p, self.v])
