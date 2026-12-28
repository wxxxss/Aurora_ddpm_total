"""Physics-space gain. Input construction sees only the direct retained flux and generated pixels."""

from support import *
import torch
from torch import nn


def basis(hour):
    x = (hour - 1.5) / 3
    dx = x - np.floor(x)
    i = np.floor(x).astype(int) % 8
    return (np.eye(8)[i] * (1 - dx[:, None]) + np.eye(8)[(i + 1) % 8] * dx[:, None]).astype("f")


P = basis(mlt)
limit = np.log(cfg["max_factor"])


def fields():
    return (
        [v + "_" + k for k in ["now", "30", "120"] for v in io.SOLAR + ["Newell"]]
        + [f"s{i+1}_{v}" for i in range(8) for v in ["cover", "mean", "p95", "present"]]
        + [f"s{i+1}_{v}" for i in range(8) for v in ["gen_mean", "gen_p95", "gen_cover"]]
    )


def features(w, y, v, f):
    observed = sector(np.where(v, y, np.nan))
    gen = sector(np.where(~v, f, np.nan))

    def stats(x):
        return np.nanmean(x, (1, 3)), np.nanpercentile(x, 95, (1, 3)), np.isfinite(x).mean((1, 3))

    m, h, c = stats(observed)
    return np.c_[
        w, np.stack([c, m, h, c > 0], 2).reshape(-1, 32), np.stack(stats(gen), 2).reshape(-1, 24)
    ].astype("f")


def standard(x, mu, sd, mode):
    z = np.nan_to_num((x - mu) / sd, nan=0.0)
    off = {"B": slice(0, 18), "C": slice(6, 18), "D": slice(0, 0), "G": slice(18, 50)}[mode]
    z[:, off] = 0
    assert not z[:, off].any() and np.isfinite(z).all()
    return torch.from_numpy(z.astype("f"))


def mlp():
    model = nn.Sequential(
        nn.Linear(74, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 8)
    )
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    assert sum(p.numel() for p in model.parameters()) == 7144
    return model


def final(y, v, f, g):
    a = np.exp(np.clip(g, -limit, limit) @ P.T)
    return np.where(v, y, f * a[..., None, :])


def tests(w, y, v, f, model, mu, sd):
    x = features(w, y, v, f)
    assert np.array_equal(P, basis(mlt + 24)) and np.allclose(P[0], (P[-1] + P[1]) / 2)
    assert np.array_equal(final(y, v, f, np.zeros((len(y), 8), "f")), f)

    def run(yy):
        inp = standard(features(w, yy, v, f), mu, sd, "D")
        g = model(inp).detach().numpy()
        return inp.numpy(), final(yy, v, f, g)

    i, z = run(y)
    ii, zz = run(np.where(v, y, 987.0))
    assert np.array_equal(i, ii) and np.array_equal(z, zz)
    assert np.array_equal(z[v], y[v]) and np.isfinite(z).all() and z.min() >= 0
    assert (~v.any(1)).any()

    def shape(u):
        return u / np.maximum(u.sum(1, keepdims=True), 1e-12)

    assert np.max(np.abs(shape(z) - shape(f)) * ~v.any(1)[:, None]) < 1.0e-5
    for mode, off in [("B", slice(0, 18)), ("C", slice(6, 18)), ("G", slice(18, 50))]:
        xx = x.copy()
        xx[:, off] = 77
        assert torch.equal(standard(x, mu, sd, mode), standard(xx, mu, sd, mode))
