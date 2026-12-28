"""Oracle diagnostic using held-out truth. Not an operational prediction."""

from inputs import *
from scipy.optimize import minimize

lo, hi = cfg["caps"]
lim = np.log(hi)
L = cfg["log_safety"]


def ratio(num, den):
    return np.divide(
        num, den, out=np.zeros_like(np.asarray(num, dtype=float)), where=den > 0
    )


def project(f, y, q):
    a = np.where(q, f, 0.0)
    scale = a.max(-2)
    unit = ratio(a, scale[..., None, :])
    return ratio((unit * np.where(q, y, 0.0)).sum(-2), (unit**2).sum(-2) * scale)


def sectors(y, f, q):
    cols = q.any(0)
    pp = P[cols].astype(float)
    a = np.where(q, f, 0.0)[:, cols]
    t = np.where(q, y, 0.0)[:, cols]
    xx = (a * a).sum(0)
    xy = (a * t).sum(0)
    yy = (t * t).sum()
    norm = max(yy, xy.sum(), xx.sum(), 1e-14)
    col = project(f, y, q)
    glob = ratio(xy.sum(), xx.sum()).item()
    x = ratio(pp.T @ xy, pp.T @ xx)
    start = [
        np.zeros(8),
        np.full(8, np.log(max(glob, 1e-10))),
        np.log(np.maximum(x, 1e-6)),
    ]

    def obj(g):
        h = np.exp(pp @ g)
        return ((xx * h - 2 * xy) @ h) / norm, (2 / norm) * pp.T @ ((xx * h - xy) * h)

    def optimize(bound, initial):
        best = np.inf
        hit = 0
        for init in initial:
            g = init.clip(-bound, bound)
            res = minimize(
                obj,
                g,
                jac=True,
                method="L-BFGS-B",
                bounds=[(-bound, bound)] * 8,
                options=dict(ftol=2e-14, gtol=2e-10, maxiter=400, maxls=55),
            )
            hit += int(not res.success)
            if not res.success:
                retry = minimize(
                    obj,
                    res.x,
                    jac=True,
                    method="SLSQP",
                    bounds=[(-bound, bound)] * 8,
                    options=dict(ftol=1e-13, maxiter=500),
                )
                if retry.success and retry.fun <= res.fun + 1.0e-13:
                    res = retry
            for u in (g, res.x):
                cost = obj(u)[0]
                if cost < best:
                    best = cost
                    ans = u
        return ans, hit

    c, nc = optimize(lim, start)
    u, nu = optimize(L, start + [c])
    near = abs(u).max() >= L - 0.001
    diff = 0.0
    if near:
        wide, more = optimize(2 * L, [u] + start)
        diff = max(0.0, obj(u)[0] - obj(wide)[0])
        nu += more
        if diff > 0:
            u = wide
    further = 0.0
    if abs(u).max() >= 2 * L - 0.001:
        extended, more = optimize(4 * L, [u])
        further = max(0.0, obj(u)[0] - obj(extended)[0])
        nu += more
        if further > 0:
            u = extended
    gains = {
        "O0": np.ones(96),
        "O1C": np.full(96, np.clip(glob, lo, hi)),
        "O1U": np.full(96, glob),
        "O2C": np.exp(P.astype(float) @ c),
        "O2U": np.exp(P.astype(float) @ u),
        "O3C": col.clip(lo, hi),
        "O3U": col,
    }
    ss = {k: np.sum((a * g[cols] - t) ** 2) for k, g in gains.items()}
    for chain in [
        ("O0", "O1C", "O2C", "O3C", "O3U"),
        ("O0", "O1U", "O2U", "O3U"),
        ("O1C", "O1U"),
        ("O2C", "O2U"),
    ]:
        for i, j in zip(chain, chain[1:]):
            assert ss[i] + 1e-7 * max(1.0, ss["O0"], yy) >= ss[j], (i, j, ss)
    return gains, dict(
        failed=nc + nu,
        bound=int(near),
        wide_delta=diff,
        further=further,
        wide_bound=int(abs(u).max() >= 4 * L - 0.001),
    )


def cross_masks(q):
    c = cfg["crossfit"]
    ix = np.arange(80) // c["block_rows"] % c["folds"]
    for j in range(c["folds"]):
        test = q & (ix == j)[:, None]
        train = q & ~test
        good = (test.sum(0) >= c["min_test"]) & (train.sum(0) >= c["min_fit"])
        if good.any():
            yield train & good, test & good


def shift(y, f, v, q):
    safe = q & (q.sum(0) >= cfg["min_points"]) & ~v.any(0)
    assert safe.any()
    a, z, d = cfg["shift_degrees"]
    deg = np.arange(a, z + d / 2, d)
    deg = deg[np.argsort(abs(deg), kind="stable")]  # zero first on tied minima
    idx = np.where(safe.any(1))[0]
    cols = np.where(safe.any(0))[0]
    sample = lat[idx][None] - deg[:, None]
    assert sample.min() >= lat[0] and sample.max() <= lat[-1] and not v[:, cols].any()
    i = np.searchsorted(lat, sample).clip(1, 79)
    w = ((sample - lat[i - 1]) / (lat[i] - lat[i - 1]))[:, :, None]
    pred = (1 - w) * f[:, cols][i - 1] + w * f[:, cols][i]
    sx = np.ix_(idx, cols)
    mask = safe[sx]
    pred[deg == 0] = f[sx]
    corrected = pred * project(pred, y[sx], mask)[:, None, :]
    errors = np.where(mask, corrected - y[sx], 0.0)
    ss = (errors**2).sum(1)
    pick = np.argmin(ss, 0)
    shared = np.argmin(ss.sum(1))
    out = {}
    for name, j in [("O4", pick), ("shared", np.full(len(cols), shared))]:
        field = np.zeros_like(f)
        field[sx] = corrected[j, :, np.arange(len(cols))].T
        out[name] = (field, deg[j])
    return safe, out


from multiprocessing import Pool
from functools import lru_cache


@lru_cache(2)
def cohort(k):
    return load(k)


def solve(job):
    k, i = job
    a = cohort(k)
    q = a["target"][i] & b[:, None]
    y = a["y"][i].astype(float)
    records = {}
    diag = []
    for m, fs in sources(a, i).items():
        cv = list(cross_masks(q))
        for s, f in enumerate(fs):
            for j, mask in enumerate([q] + [z[0] for z in cv]):
                g, info = sectors(y, f.astype(float), mask)
                diag.append(dict(info, primary=int(j == 0)))
                for name, x in g.items():
                    records[f"{m}_{s}_{j}_{name}"] = x
    np.savez_compressed(tmp / f"gain_{k}_{i}.npz", **records)
    return diag


if __name__ == "__main__":
    checks = json.loads((tmp / "checks.json").read_text())
    for k in cfg["cohorts"]:
        assert checks[k]["hash"] == sha(cache / f"t_{k}.npz")
    jobs = [(k, i) for k, n in cfg["cohorts"].items() for i in range(n)]
    with Pool(10) as pool:
        stats = []
        for j, d in enumerate(pool.imap_unordered(solve, jobs)):
            stats.extend(d)
            if j % 10 == 0:
                print(j, len(stats), flush=True)
    info = pd.DataFrame(stats)
    print(info.groupby("primary").agg(["sum", "max"]).to_string())
    info.agg(["sum", "max"]).to_json(tmp / "solver.json")
