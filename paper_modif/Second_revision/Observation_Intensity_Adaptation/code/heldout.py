"""Assemble only locked evaluation support and factorized predictions."""

from adapter import *
from metrics import arr, baseline
from scipy.optimize import linear_sum_assignment
from functools import lru_cache


@lru_cache(None)
def original(year):
    return dict(np.load(cache / f"s{year}.npz")), np.load(cache / f"w{year}.npz")["w"]


def locked(k, extra=False):
    if k == "polar":
        rows, a = check(k)
        v = guard(a["known"], rows)[4:]
        f, h = [arr(k, "guard", m) for m in modes[::-1]]
        base = a["known"][4:]
        rows = rows[4:]
        y = a["truth"][4:]
        o = a["ref"][4:]
    else:
        ids, u = central(extra)
        if extra:
            rows = read(B / "ssusi_extra.json")
        else:
            rows = read(C / k / "cases.json")[4:]
            ids = np.array(ids) - 4
            u = {name: q[4:] for name, q in u.items()}
        pair = []
        for m in modes[::-1]:
            z = (
                arr(k, "extra", m)
                if extra
                else np.stack(
                    [np.load(C / k / (tag(m, s) + ".npz"))["observed"][4:] for s in seeds]
                )
            )
            z[:, ids] = arr(k, "central_ext" if extra else "central", m)[:, ids]
            pair.append(z)
        f, h = pair
        v = base = u["known"]
        y = u["truth"]
        o = u["ref"]
    winds = []
    for j, r in enumerate(rows):
        src, w = original(utc(r["t"]).year)
        ids = np.where(abs(src["t"] - r["t"]) < 1e-5)[0]
        assert len(ids) and any(np.allclose(src["y"][i], y[j], equal_nan=True) for i in ids)
        winds.append(w[ids[0]])
    target = np.isfinite(y) & ~base
    if k == "polar":
        assert not ((np.roll(target, 1, 2) | np.roll(target, -1, 2)) & v).any()
    for z in f, h:
        assert (
            np.isfinite(z).all()
            and (z >= 0).all()
            and np.array_equal(z[:, v], np.broadcast_to(y[v], z[:, v].shape))
        )
    return dict(
        y=y,
        v=v,
        t=np.array([r["t"] for r in rows]),
        w=np.array(winds),
        f=f.transpose(1, 0, 2, 3),
        h=h.transpose(1, 0, 2, 3),
        o=o,
        target=target,
        c=np.array([r["c"] for r in rows]),
        group=np.array([r.get("group", k) for r in rows]),
    )


def permutations(t, v, matched):
    # One-to-one derangements of complete histories within each cohort.
    rng = np.random.default_rng(148 + int(matched))
    n = len(t)
    day = t // 86400
    d = abs(day[:, None] - day)
    cov = sector(v).mean((1, 3))
    cost = np.minimum(d, 365 - d) / 90 + 3 * np.abs(cov[:, None] - cov).mean(2)
    seen = set()
    result = []
    for _ in range(10000):
        c = rng.gumbel(size=(n, n)) * 0.35 + cost * matched + (d < 2) * 1.0e6
        dest = linear_sum_assignment(c)[1]
        if tuple(dest) in seen:
            continue
        assert (d[np.arange(n), dest] >= 2).all()
        seen.add(tuple(dest))
        result.append(dest)
        if len(result) == cfg["permutations"]:
            return np.array(result)
    raise RuntimeError("not enough unique derangements")


fit = read(cache / "fit.json")


@lru_cache(None)
def network(mode, seed, alt=False):
    key = f"{mode}{int(bool(fit['chosen'])!=alt)}_{seed}"
    p = cache / "models" / (key + ".pt")
    assert digest(p) == fit["log"][key]["sha"]
    checkpoint = torch.load(p, map_location="cpu")
    assert checkpoint["fields"] == fields() and checkpoint["config"] == cfg
    model = mlp()
    model.load_state_dict(checkpoint["state"])
    model.eval()
    return model, checkpoint["mu"], checkpoint["sd"]


@torch.no_grad()
def gains(t, y, v, w, f, shuffle=True):
    n = len(t)
    rep = lambda a: np.repeat(a, 5, axis=0)
    x = features(rep(w), rep(y), rep(v), f.reshape(-1, 80, 96))
    dest = {k: permutations(t, v, i) for i, k in enumerate(["E", "M"])} if shuffle else {}
    results = {}
    for key, z in fit["static"].items():
        results[key] = np.broadcast_to(np.array(z, "f"), (n, 1, 1, 5, 8))
    for key in "BCDGFXEM" if shuffle else "BCDF":
        mode = key if key in "BCG" else "D"
        xx = x[None].copy()
        if key in dest:
            xx = np.repeat(xx, len(dest[key]), 0)
            xx[:, :, :18] = rep(w[dest[key]].reshape(-1, 18)).reshape(len(xx), -1, 18)
        z = []
        for seed in cfg["seeds"]:
            net, mu, sd = network(mode, seed, key == "X")
            if key == "F":
                xx[:, :, :18] = mu[:18]
            inp = standard(xx.reshape(-1, 74), mu, sd, mode)
            z.append(net(inp).numpy().reshape(len(xx), n, 5, 8))
        results[key] = np.stack(z, 2).transpose(1, 0, 2, 3, 4)
    return results, dest


def prepare():
    groups = {}
    for k, ex in [("polar", False), ("ssusi", False), ("ssusi", True)]:
        a = locked(k, ex)
        for name in np.unique(a["group"]):
            groups[str(name)] = {key: z[a["group"] == name] for key, z in a.items()}
    blind = dict(np.load(cache / "blind.npz"))
    groups["night05"] = dict(
        t=blind["t"],
        v=blind["v"],
        w=blind["w"],
        y=blind["y"],
        target=np.isfinite(blind["y"]) & ~blind["v"],
        f=blind["f"].transpose(1, 0, 2, 3),
        c=np.zeros(len(blind["t"])),
    )
    for key, a in groups.items():
        ok = np.isfinite(a["w"]).all(1)
        print(key, len(ok), ok.sum())
        if key != "polar":
            gains0, perm = gains(*(a[n][ok] for n in ["t", "y", "v", "w", "f"]))
            np.savez(cache / f"g_{key}.npz", **gains0, perm_E=perm["E"], perm_M=perm["M"])
        np.savez(cache / f"t_{key}.npz", **a, ok=ok)
    s = dict(np.load(cache / "strong.npz"))
    # The incomplete 120 min history is excluded. Only instantaneous or fixed inputs are interpretable.
    g, _ = gains(
        np.zeros(1), s["y"][None], np.isfinite(s["y"])[None], s["w"][None], s["f"][None], False
    )
    np.savez(cache / "g_strong.npz", **{k: g[k] for k in "BCF"})


if __name__ == "__main__":
    prepare()
