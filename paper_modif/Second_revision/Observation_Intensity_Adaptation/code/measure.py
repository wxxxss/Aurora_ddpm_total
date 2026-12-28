"""Score common hidden pixels only. Reduce repeats within each case before date inference."""

from heldout import *
from metrics import score
import pandas as pd
from multiprocessing import Pool


def corr_batch(x, y):
    a = x - np.nanmean(x, 1, keepdims=True)
    d = y - np.nanmean(y)
    return np.nansum(a * d, 1) / np.sqrt(np.nansum(a * a, 1) * np.nansum(d * d))


def basic(pred, t):
    err = pred - t
    return dict(
        npix=len(t),
        mae=np.abs(err).mean(1),
        rmse=np.sqrt(np.mean(err**2, 1)),
        bias=err.mean(1),
        truth=t.mean(),
        pred=pred.mean(1),
        under=(err < 0).mean(1),
        over=(err > 0).mean(1),
        peakerr=np.abs(pred.max(1) - t.max()),
        pmax=pred.max(1),
        ymax=t.max(),
    )


def shape_stats(z, y, q, c, v, f):
    # Match the reference paired 0.5-hour centres, including support tests.
    def centre(a):
        p = np.where(q[None, b, :][:, :, gapcol(c)], a[:, b, :][:, :, gapcol(c)], np.nan).reshape(
            len(a), 40, 16, 2
        )
        p = np.nanmean(p, 3)
        w = np.nansum(p, 1)
        mu = np.nansum(p * lat[None, b, None], 1) / w
        mu[(w < 1.0e-5) | (np.isfinite(p).sum(1) < 8)] = np.nan
        return mu, np.nanmax(p, axis=1)

    u, strength = centre(y[None])
    a, _ = centre(z)
    good = np.isfinite(a + u) & (strength >= 0.2)
    aa = np.where(good, a, np.nan)
    uu = np.where(good, u, np.nan)
    aa -= np.nanmean(aa, 1)[:, None]
    uu -= np.nanmean(uu, 1)[:, None]
    cr = np.nansum(aa * uu, 1) / np.sqrt(np.nansum(aa * aa, 1) * np.nansum(uu * uu, 1))
    cr[(good.sum(1) < 4) | (np.nanstd(aa, 1) < 0.05) | (np.nanstd(uu, 1) < 0.05)] = np.nan
    gr = []
    jump = []
    sector_edges = []
    for axis in (0, 1):
        for shift in [-1, 1]:
            i, j = np.where(q & np.roll(v, shift, axis))
            ii = (i - shift) % 80 if axis == 0 else i
            jj = (j - shift) % 96 if axis == 1 else j
            jump.append(abs(z[:, i, j] - y[ii, jj]))
        i, j = np.where(q & np.roll(q, 1, axis))
        dif = abs(z[:, i, j] - z[:, i - 1 if axis == 0 else i, j - 1 if axis == 1 else j])
        gr.append(dif)
        if axis == 1:
            sector_edges.append(dif[:, j % 12 == 0])
    from metrics import edges

    qflux = edges(y, q).mean()
    ans = dict(
        center=np.nanmean(abs(a - u), 1),
        cr=cr,
        trend=np.nanmean(abs(np.diff(a - u, axis=1)), 1),
        grad=np.hstack(gr).mean(1) / qflux if qflux > 0 else np.nan,
        jump=np.hstack(jump).mean(1),
        sector_jump=np.hstack(sector_edges).mean(1),
    )

    def norm(x):
        return x / np.maximum(x.sum(1, keepdims=True), 1e-12)

    for name, mask in [("whole", ~v.any(0)), ("mixed", v.any(0) & ~v.all(0))]:
        # Fraction of column flux redistributed relative to matched A, full physical map.
        ans[name] = abs(norm(z[:, :, mask]) - norm(f[:, :, mask])).sum(1).mean(1) * 0.5
    return ans


def regions(q, v, y, c):
    rr, cc = np.where(q)
    dist = abs((np.arange(96)[:, None] - np.arange(96) + 48) % 96 - 48) / 4
    near = np.min(dist[:, v.any(0)], axis=1)[cc]
    local = np.full(len(cc), np.inf)
    for r in np.unique(rr):
        cols = v[r - 2 : r + 3].any(0)
        if cols.any():
            local[rr == r] = dist[cc[rr == r]][:, cols].min(1)
    parts = {"overall": np.ones(len(rr), bool)}
    for tag, d in [("r", near), ("l", local)]:
        for i, (a, z) in enumerate(zip([0, 0.5, 1, 2, 3, 4], [0.5, 1, 2, 3, 4, np.inf])):
            parts[tag + str(i)] = (d > a) & (d <= z) & np.isfinite(d)
    for i in range(8):
        parts[f"S{i+1}"] = cc // 12 == i
    for i, n in enumerate(["night", "dawn", "day", "dusk"]):
        parts[n] = ((cc + 12) % 96) // 24 == i
    d = abs((mlt[cc] - c + 12) % 24 - 12)
    parts["centre"] = d <= 1
    parts["edge"] = d >= 3
    return parts


def evaluate(key):
    data = dict(np.load(cache / f"t_{key}.npz"))
    ok = data["ok"]
    logs = []
    seedrows = []
    coefs = []
    gains0 = {} if key == "polar" else dict(np.load(cache / f"g_{key}.npz"))
    cap = read(cache / ("inventory1997.json" if key == "polar" else "inventory2006.json"))["cap"]
    for i, t in enumerate(data["t"]):
        y, v, f, target, w, c = [data[n][i] for n in ["y", "v", "f", "target", "w", "c"]]
        q = target & b[:, None]
        truth = y[q].astype(float)
        parts = regions(q, v, y, c)
        methods = {"A": f}
        if "o" in data:
            methods["H"] = data["h"][i]
            for m, z in baseline(y, v, data["o"][i]).items():
                if m == "I":
                    assert z.min() > -1e-9
                    z = np.maximum(z, 0)  # round-off in polar Delaunay weights
                if m != "T":
                    methods[m] = np.where(v, y, z)[None]
        ix = ok[:i].sum()
        gains_i = (
            {n: g[ix] for n, g in gains0.items() if not n.startswith("perm")} if ok[i] else {}
        )
        info = dict(
            group=key,
            case=i,
            utc=str(utc(t)),
            date=str(utc(t).date()),
            kp=kp(t),
            speed=w[3],
            bz=w[2],
            ec=w[5],
            eligible=bool(ok[i]),
        )
        night = (mlt >= 21) | (mlt < 3)
        day = (mlt >= 9) & (mlt < 15)
        dmask = v & day & b[:, None]
        nmask = q & night

        def forecast(g):
            return final(y, v, f, g).reshape(-1, 80, 96)

        if gains_i:
            ref = forecast(gains_i["D"])[:, q]
        for m in list(methods) + list(gains_i):
            if m in methods:
                z = methods[m]
            else:
                g = gains_i[m]
                z = forecast(g)
                for j in range(8):
                    alpha = np.exp(np.clip(g[..., j], -limit, limit))
                    da = abs(alpha - np.exp(np.clip(gains_i["D"][..., j], -limit, limit)))
                    coefs.append(
                        dict(
                            **info,
                            method=m,
                            sector=j + 1,
                            mean=alpha.mean(),
                            sd=alpha.std(),
                            change=da.mean(),
                            bound=(abs(g[..., j]) >= limit).mean(),
                        )
                    )
            assert (z >= 0).all() and np.isfinite(z).all() and (z[:, v] == y[v]).all()
            pred = z[:, q].astype(float)
            compare = m in ["E", "M", "F"]
            if compare:
                delta = (pred.reshape(-1, 15, len(truth)) - ref).reshape(pred.shape)
            shape = shape_stats(
                z, y, q, c, v, np.tile(f, (len(z) // 5, 1, 1)) if len(z) > 1 else f[:1]
            )
            for tag, mask in parts.items():
                if not mask.any():
                    continue
                if key not in ("ssusi", "polar") and tag not in (
                    "overall",
                    "night",
                    "centre",
                    "edge",
                ):
                    continue
                a = pred[:, mask]
                u = truth[mask]
                values = basic(a, u)
                if compare:
                    change = delta[:, mask]
                    values.update(
                        delta=abs(change).mean(1), delta_rms=np.sqrt((change**2).mean(1))
                    )
                if tag == "overall":
                    values.update(
                        **shape,
                        r=corr_batch(a, u),
                        peak=a.max(1) / u.max() if u.max() > 0 else np.nan,
                        falsepeak=(a.max(1) > np.maximum(2 * u.max(), 10)),
                        falsehigh=((a >= 5) & (u < 1)).mean(1),
                        p95=np.percentile(a, 95, 1),
                        p99=np.percentile(a, 99, 1),
                        y95=np.percentile(u, 95),
                        y99=np.percentile(u, 99),
                    )
                    if (u < 1).any():
                        values["background"] = a[:, u < 1].mean(1)
                    if nmask.sum() >= 192 and dmask.sum() >= 192:
                        daylevel = y[dmask].mean()
                        values.update(
                            daylevel=daylevel,
                            nightlevel=y[nmask].mean(),
                            nightpred=z[:, nmask].mean(1),
                            contrast_err=abs(z[:, nmask].mean(1) - y[nmask].mean()),
                        )
                    if m == "A":
                        prior = score(y, z[0], q, c)
                        for name in ["mae", "rmse", "center", "trend", "grad", "peak", "cr"]:
                            assert np.allclose(
                                values[name][0], prior[name], atol=1e-5, equal_nan=True
                            ), (name, values[name][0], prior[name])
                for threshold in [1, 2, 5, 10, cap] if tag == "overall" else [5]:
                    high = u > cap if threshold == cap else u >= threshold
                    if high.any():
                        extra = basic(a[:, high], u[high])
                        suffix = "cap" if threshold == cap else str(threshold)
                        values.update({n + suffix: s for n, s in extra.items()})
                if tag == "overall" and len(z) >= 5:
                    nt = 1 if len(z) == 5 else 3
                    for name in ["mae", "mae5", "bias5", "rmse", "peakerr"]:
                        if name not in values:
                            continue
                        for j, a0 in enumerate(values[name].reshape(-1, nt, 5).mean(0)):
                            seedrows.append(
                                dict(
                                    **info,
                                    method=m,
                                    metric=name,
                                    trainseed=cfg["seeds"][j] if nt == 3 else 0,
                                    **{str(s): u0 for s, u0 in zip(seeds, a0)},
                                )
                            )
                logs.append(
                    dict(
                        **info,
                        method=m,
                        region=tag,
                        **{n: np.nanmean(s) for n, s in values.items()},
                    )
                )
        print(key, i, flush=True)
    for name, rows in [("metrics", logs), ("draws", seedrows), ("alpha", coefs)]:
        if rows:
            pd.DataFrame(rows).to_pickle(cache / f"{name}_{key}.pkl")


groups = ["polar", "ssusi", "control", "high", "cross", "night05"]
if __name__ == "__main__":
    with Pool(6) as p:
        p.map(evaluate, groups)
