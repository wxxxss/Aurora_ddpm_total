"""Matched-support structure and movement diagnostics. No parameter fitting."""

from validate import (
    B,
    work,
    cfg,
    main,
    prior,
    center,
    eligible_profiles,
    structure,
    b,
    lat,
    mlt,
    gapcol,
    load,
    seeds,
    modes,
    read,
    utc,
    np,
)
from measure_oracle import flux, mean, top
from multiprocessing import Pool
from functools import lru_cache
from scipy.ndimage import maximum_filter1d
import pandas as pd


@lru_cache(None)
def arrays(k):
    d = load(k)
    models = dict(U=d["f"])
    if "h" in d:
        models.update(C=d["h"], O=d["o"][:, None])
    for label, m in zip("CU", modes):
        if label not in models:
            continue
        if k in main:
            z = prior(k, m)
        else:
            key = "night05" if k == "night05" else "extra"
            z = np.stack([np.load(work / f"{key}_{label}0_{s}.npy") for s in seeds], 1)
            if key == "extra":
                z = z[[r["group"] == k for r in read(B / "ssusi_extra.json")]]
        assert z.shape == d["f"].shape and np.isfinite(z).all() and z.min() >= 0
        models[label + "0"] = z
    return d, models


def setup(k, i, mode):
    d, models = arrays(k)
    y = d["y"][i].astype(float)
    v = d["v"][i]
    c = d["c"][i]
    q = d["target"][i] & b[:, None]
    if k == "night05":
        q &= (mlt >= 21) | (mlt < 3)
    assert q.any() and not (q & v).any()
    f = {m: x[i].astype(float) for m, x in models.items()}
    if mode == "shuffle":
        f = {m: z[:1] for m, z in f.items() if m != "O"}
        for m in "UC":
            f[m + "s"] = np.load(work / f"{k}_{m}s.npy")[i, None].astype(float)
    elif mode == "field":
        f = {m: z.mean(0, keepdims=True) for m, z in f.items()}
    t, strength = center(y, q, c)
    p = {m: np.stack([center(z, q, c)[0] for z in a]) for m, a in f.items()}
    bins = np.isfinite(t) & np.isfinite(np.concatenate(list(p.values()))).all(0)
    active = bins & (strength >= 0.2)
    ratio = active.sum() >= 4 and t[active].std() >= 0.05
    cr = ratio and all((a[:, active].std(1) >= 0.05).all() for a in p.values())
    valid = eligible_profiles(y, q, np.concatenate(list(f.values())))
    return y, v, c, q, f, t, p, bins, active, ratio, cr, valid


def regions(q, v, c):
    ids = gapcol(c).reshape(-1, 2)
    delta = abs((mlt[:, None] - mlt[None, :] + 12) % 24 - 12)
    near = delta[:, v.any(0)].min(1)
    band = maximum_filter1d(v, size=5, axis=0)
    local = np.array([delta[:, a].min(1, initial=np.inf) for a in band])

    def split(x):
        return np.where(x <= 1, 0, np.where(x >= 3, 2, 1))

    geo = split(abs((mlt - c + 12) % 24 - 12))
    g = split(abs(np.arange(16) * 0.5 - 3.875))
    for j, n in enumerate(("core", "middle", "edge")):
        yield n, q & (geo == j), g == j

    def dist(a):
        return np.where(np.isfinite(a), np.searchsorted([0.5, 1, 2, 3, 4], a), -1)

    for name, d in [("r", np.broadcast_to(near, q.shape)), ("l", local)]:
        x = np.where(q, d, np.nan)
        h = dist(np.nanmedian(x[:, ids].transpose(1, 0, 2).reshape(16, -1), 1))
        cols = dist(np.nanmedian(x, 0))
        for j in range(6):
            # Pixel scores use actual distances. Profiles and bins stay intact.
            yield name + str(j), q & (dist(d) == j), h == j, cols == j


def movement(t, before, after):
    r = t - before
    d = after - before
    delta = abs(r) - abs(r - d)
    step = lat[1] - lat[0]
    ok = (abs(r) >= step) & (abs(d) >= step)
    same = (r * d > 0) & ok
    cross = 2 * (r @ d) / len(r)
    cost = (d @ d) / len(r)
    gain = (r @ r - (r - d) @ (r - d)) / len(r)
    assert abs(gain - cross + cost) < 1e-9
    return dict(
        change=abs(d).mean(),
        closer=mean(delta > 0),
        farther=mean(delta < 0),
        resolved=ok.mean(),
        direction=mean(same[ok]),
        wrong=mean(~same[ok]),
        under=mean((same & (abs(r) - abs(d) >= step))[ok]),
        over=mean((same & (abs(d) - abs(r) >= step))[ok]),
        aligned_gain=mean(delta[same]),
        cross=cross,
        cost=cost,
        net=gain,
    )


def trajectory(t, p, bins, links):
    e = p - t
    z = e[bins]
    r = dict(
        bins=bins.sum(),
        links=links.sum(),
        center=mean(abs(z)),
        trend=mean(abs(np.diff(e)[links])),
    )
    if len(z):
        r.update(
            center_bias=z.mean(),
            position=abs(z.mean()),
            offset2=z.mean() ** 2,
            center_rmse=np.sqrt(np.mean(z * z)),
            mse=np.mean(z * z),
            shape2=z.var(),
        )
        assert abs(r["mse"] - r["offset2"] - r["shape2"]) < 1e-9
        if len(z) > 1:
            r.update(anomaly=z.std(), anom_mae=mean(abs(z - z.mean())))
    return r


def case(job):
    k, i = job
    rows = []
    date = str(utc(arrays(k)[0]["t"][i]).date())
    for mode in ["seed", "field"] + (["shuffle"] if k in main else []):
        y, v, c, q, f, t, p, bins, active, ratio, cr, valid = setup(k, i, mode)
        scopes = [("all", q, bins)]
        if mode == "seed":
            scopes += list(regions(q, v, c))
        ids = gapcol(c)
        present = q.any(0)[ids]
        bridge = present[1:-1:2] & present[2::2]
        for m, fields in f.items():
            for j, z in enumerate(fields):
                a = p[m][j]
                mass = np.where(q, z, 0).sum(0)
                truth = np.where(q, y, 0).sum(0)
                diff = np.where(q, y, 0) / np.maximum(truth, 1e-12) - np.where(
                    q, z, 0
                ) / np.maximum(mass, 1e-12)
                w1 = np.diff(lat) @ abs(np.cumsum(diff, 0)[:-1])
                for name, h, region, *cols in scopes:
                    mask = bins & region
                    prof = valid & (cols[0] if cols else h.any(0))
                    if not (mask.any() or h.any() or prof.any()):
                        continue
                    r = trajectory(t, a, mask, mask[:-1] & mask[1:] & bridge)
                    if name == "all":
                        old = structure(y, z, q, c, valid)
                        assert np.isclose(
                            old.get("w1", np.nan), mean(w1[prof]), equal_nan=True
                        )
                        old.update(flux(y, z, q, True))
                        old.update(r)
                        r = old
                        r.update(
                            cr=(
                                np.corrcoef(t[active], a[active])[0, 1]
                                if cr
                                else np.nan
                            ),
                            amplitude=(
                                a[active].std() / t[active].std() if ratio else np.nan
                            ),
                            true_bins=np.isfinite(t).sum(),
                            missing_bins=(np.isfinite(t) & ~np.isfinite(a)).sum(),
                            common_lost=(np.isfinite(t) & ~bins).sum(),
                            active_anom=(
                                np.std((a - t)[active]) if active.sum() > 1 else np.nan
                            ),
                            eligible=((q.sum(0) >= 8) & (truth >= 1e-5)).sum(),
                            possible_zero=(
                                (q.sum(0) >= 8) & (truth >= 1e-5) & (mass == 0)
                            ).sum(),
                        )
                    else:
                        r.update(profiles=prof.sum(), w1=mean(w1[prof]), npx=h.sum())
                        if h.any():
                            n = int(np.ceil(0.05 * h.sum()))
                            r.update(
                                rmse=np.sqrt(np.mean((y[h] - z[h]) ** 2)),
                                dice5=top(y[h], n) @ top(z[h], n) / n,
                            )
                    if m in ("U", "C") and mask.any():
                        r.update(movement(t[mask], p[m + "0"][j, mask], a[mask]))
                    rows.append(
                        dict(
                            group=k,
                            case=i,
                            date=date,
                            mode=mode,
                            method=m,
                            scope=name,
                            seed=seeds[j],
                            **r,
                        )
                    )
    return rows


if __name__ == "__main__":
    jobs = [(k, i) for k in cfg["groups"] for i in range(len(load(k)["y"]))]
    with Pool(8) as pool:
        df = pd.DataFrame([row for part in pool.imap(case, jobs) for row in part])
    df.to_pickle(work / "metrics.pkl")
    print(df.shape)
    print(
        df.query("mode=='seed' and scope=='all'")
        .groupby(["group", "method"])[
            ["center", "w1", "anomaly", "trend", "cr", "rmse"]
        ]
        .mean()
        .to_string()
    )
