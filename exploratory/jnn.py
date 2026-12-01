"""Small JAX building blocks: dense layers, MLPs, GRU cell, Adam, tree helpers."""
import jax
import jax.numpy as jnp
import numpy as np

tmap = jax.tree_util.tree_map


def dense(key, i, o, scale=1.0):
    return {"w": jax.random.normal(key, (i, o)) * scale * np.sqrt(1.0 / i), "b": jnp.zeros(o)}


def mlp_init(key, sizes, out_scale=1.0):
    ks = jax.random.split(key, len(sizes) - 1)
    return [dense(k, a, b, out_scale if n == len(sizes) - 2 else 1.0) for n, (k, a, b) in enumerate(zip(ks, sizes[:-1], sizes[1:]))]


def mlp(p, x, act=jax.nn.elu):
    for i, l in enumerate(p):
        x = x @ l["w"] + l["b"]
        if i < len(p) - 1:
            x = act(x)
    return x


def gru_init(key, i, h):
    k1, k2 = jax.random.split(key)
    return {"wi": jax.random.normal(k1, (i, 3 * h)) * np.sqrt(1.0 / i),
            "wh": jax.random.normal(k2, (h, 3 * h)) * np.sqrt(1.0 / h), "b": jnp.zeros(3 * h)}


def gru(p, h, x):
    gi = x @ p["wi"] + p["b"]; gh = h @ p["wh"]
    H = h.shape[-1]
    r = jax.nn.sigmoid(gi[..., :H] + gh[..., :H])
    u = jax.nn.sigmoid(gi[..., H:2 * H] + gh[..., H:2 * H] - 1.0)
    c = jnp.tanh(gi[..., 2 * H:] + r * gh[..., 2 * H:])
    return u * h + (1 - u) * c


def adam_init(params):
    z = tmap(jnp.zeros_like, params)
    return {"m": z, "v": z, "t": jnp.zeros((), jnp.int32)}


def adam_step(params, grads, st, lr, clip=100.0):
    gn = jnp.sqrt(sum(jnp.sum(g ** 2) for g in jax.tree_util.tree_leaves(grads)))
    s = jnp.minimum(1.0, clip / (gn + 1e-8))
    grads = tmap(lambda g: g * s, grads)
    t = st["t"] + 1
    m = tmap(lambda a, g: 0.9 * a + 0.1 * g, st["m"], grads)
    v = tmap(lambda a, g: 0.999 * a + 0.001 * g * g, st["v"], grads)
    mh = tmap(lambda a: a / (1 - 0.9 ** t), m); vh = tmap(lambda a: a / (1 - 0.999 ** t), v)
    params = tmap(lambda p, a, b: p - lr * a / (jnp.sqrt(b) + 1e-8), params, mh, vh)
    return params, {"m": m, "v": v, "t": t}, gn


def n_params(tree):
    return int(sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(tree)))
