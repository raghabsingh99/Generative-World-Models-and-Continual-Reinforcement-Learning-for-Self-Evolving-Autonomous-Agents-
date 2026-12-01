"""Minimal NumPy neural networks: ensemble MLP with shared trunk and context heads,
manual backprop and Adam."""
import numpy as np


class Adam:
    def __init__(self, lr=1e-3):
        self.lr = lr; self.m = {}; self.v = {}; self.t = 0

    def step(self, params, grads):
        self.t += 1
        b1, b2 = 0.9, 0.999
        for k, g in grads.items():
            if k not in self.m or self.m[k].shape != g.shape:
                self.m[k] = np.zeros_like(g); self.v[k] = np.zeros_like(g)
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh = self.m[k] / (1 - b1 ** self.t); vh = self.v[k] / (1 - b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def init(rng, E, i, o):
    return rng.normal(0, np.sqrt(1.0 / i), (E, i, o)), np.zeros((E, 1, o))


class EnsembleModel:
    """E members; trunk = 2 tanh layers; per-context linear output heads."""
    TRUNK = ("W1", "b1", "W2", "b2")

    def __init__(self, rng, E=5, din=6, dout=4, hid=64, lr=2e-3):
        self.E = E
        self.p = {}
        self.p["W1"], self.p["b1"] = init(rng, E, din, hid)
        self.p["W2"], self.p["b2"] = init(rng, E, hid, hid)
        W3, b3 = init(rng, E, hid, dout)
        self.p["H"] = W3[None]; self.p["hb"] = b3[None]   # (C,E,hid,out), (C,E,1,out)
        self.opt = Adam(lr)
        self.F = None; self.anchor = None; self.lam = 0.0
        self.ver = 0; self._c32 = (-1, None)

    @property
    def n_heads(self):
        return self.p["H"].shape[0]

    def add_head(self, copy_from):
        self.p["H"] = np.concatenate([self.p["H"], self.p["H"][copy_from:copy_from + 1].copy()])
        self.p["hb"] = np.concatenate([self.p["hb"], self.p["hb"][copy_from:copy_from + 1].copy()])
        self.ver += 1
        return self.n_heads - 1

    def trunk(self, X):
        """X: (E,B,din) -> h1,h2"""
        h1 = np.tanh(X @ self.p["W1"] + self.p["b1"])
        h2 = np.tanh(h1 @ self.p["W2"] + self.p["b2"])
        return h1, h2

    def predict(self, X, head):
        """X (E,B,din) with a single head index -> (E,B,out). Inference runs in float32."""
        if self._c32[0] != self.ver:
            self._c32 = (self.ver, {k: v.astype(np.float32) for k, v in self.p.items()})
        q = self._c32[1]; X = X.astype(np.float32)
        h2 = np.tanh(np.tanh(X @ q["W1"] + q["b1"]) @ q["W2"] + q["b2"])
        return (h2 @ q["H"][head] + q["hb"][head]).astype(np.float64)

    def grads(self, X, Y, C):
        """X (E,B,din), Y (E,B,out), C (E,B) head ids. MSE loss."""
        E, B, _ = X.shape
        h1, h2 = self.trunk(X)
        ei = np.arange(E)[:, None]
        Wsel = self.p["H"][C, ei]            # (E,B,hid,out)
        bsel = self.p["hb"][C, ei][:, :, 0]  # (E,B,out)
        out = np.einsum("ebh,ebho->ebo", h2, Wsel) + bsel
        d = 2 * (out - Y) / (B * Y.shape[2])
        loss = float(np.mean((out - Y) ** 2))
        g = {}
        gH = np.zeros_like(self.p["H"]); ghb = np.zeros_like(self.p["hb"])
        np.add.at(gH, (C, np.broadcast_to(ei, C.shape)), h2[..., :, None] * d[..., None, :])
        np.add.at(ghb, (C, np.broadcast_to(ei, C.shape)), d[:, :, None, :])
        g["H"], g["hb"] = gH, ghb
        dh2 = np.einsum("ebo,ebho->ebh", d, Wsel) * (1 - h2 ** 2)
        g["W2"] = np.transpose(h1, (0, 2, 1)) @ dh2; g["b2"] = dh2.sum(1, keepdims=True)
        dh1 = (dh2 @ np.transpose(self.p["W2"], (0, 2, 1))) * (1 - h1 ** 2)
        g["W1"] = np.transpose(X, (0, 2, 1)) @ dh1; g["b1"] = dh1.sum(1, keepdims=True)
        return g, loss

    def train_step(self, X, Y, C):
        g, loss = self.grads(X, Y, C)
        if self.lam > 0 and self.F is not None:
            for k in self.TRUNK:
                g[k] = g[k] + self.lam * self.F[k] * (self.p[k] - self.anchor[k])
        self.opt.step(self.p, g)
        self.ver += 1
        return loss

    def consolidate(self, batches, lam):
        """Online EWC: accumulate diagonal empirical Fisher of trunk parameters."""
        Fn = {k: np.zeros_like(self.p[k]) for k in self.TRUNK}
        for X, Y, C in batches:
            g, _ = self.grads(X, Y, C)
            for k in self.TRUNK:
                Fn[k] += g[k] ** 2 / len(batches)
        tot = np.mean(np.concatenate([Fn[k].ravel() for k in self.TRUNK])) + 1e-12
        Fn = {k: Fn[k] / tot for k in self.TRUNK}
        self.F = Fn if self.F is None else {k: self.F[k] + Fn[k] for k in self.TRUNK}
        self.anchor = {k: self.p[k].copy() for k in self.TRUNK}
        self.lam = lam

    def n_params(self):
        return int(sum(v.size for v in self.p.values()))


class MLP:
    """Single tanh MLP (for PPO policy / value)."""
    def __init__(self, rng, sizes, out_scale=1.0, lr=3e-4):
        self.p = {}
        for i in range(len(sizes) - 1):
            self.p[f"W{i}"] = rng.normal(0, np.sqrt(1.0 / sizes[i]), (sizes[i], sizes[i + 1]))
            self.p[f"b{i}"] = np.zeros(sizes[i + 1])
        self.p[f"W{len(sizes) - 2}"] *= out_scale
        self.L = len(sizes) - 1; self.opt = Adam(lr)

    def forward(self, X):
        hs = [X]
        for i in range(self.L):
            z = hs[-1] @ self.p[f"W{i}"] + self.p[f"b{i}"]
            hs.append(np.tanh(z) if i < self.L - 1 else z)
        self.cache = hs
        return hs[-1]

    def backward(self, dout):
        hs = self.cache; g = {}; d = dout
        for i in reversed(range(self.L)):
            g[f"W{i}"] = hs[i].T @ d; g[f"b{i}"] = d.sum(0)
            if i > 0:
                d = (d @ self.p[f"W{i}"].T) * (1 - hs[i] ** 2)
        return g
