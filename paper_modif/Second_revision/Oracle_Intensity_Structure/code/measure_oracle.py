"""Oracle diagnostic using held-out truth. Not an operational prediction.
Structure uses jointly supported columns. All spatial scores use original flux.
"""

from solve import *
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from metrics import center


def mean(x):
    return np.mean(x) if len(x) else np.nan


def corr(x, z, eps=0.05):
    use = np.isfinite(x + z)
    if use.sum() < 4 or min(x[use].std(), z[use].std()) < eps:
        return np.nan
    return np.corrcoef(x[use], z[use])[0, 1]


def top(x, n):
    cut = np.partition(x, -n)[-n]
    above = x > cut
    ties = x == cut
    return above + ties * ((n - above.sum()) / ties.sum())


def spatial(y, z, q):
    x = y[q]
    a = z[q]
    r = {}
    for p in cfg["top"]:
        n = int(np.ceil(len(x) * p))
        k = str(int(p * 100))
        r["dice" + k] = top(a, n) @ top(x, n) / n
        r["random" + k] = n / len(x)
    idx = np.where(q)[1]
    maximum = np.where(q, z, -np.inf).max(0)
    # Uniform tie expectation for all equal predicted maxima in each supported column.
    loc = (z == maximum) & q
    coords = lat[np.where(q)[0]]
    dist = np.sum(abs(lat[:, None] - coords) * loc[:, idx], 0) / loc[:, idx].sum(0)
    rank = top(a, int(np.ceil(len(x) * 0.1)))
    for h in cfg["thresholds"]:
        sel = x >= h
        if sel.any():
            r["peakdist" + str(h)] = dist[sel].mean()
            r["in_top10_" + str(h)] = rank[sel].mean()
    return r


def flux(y, z, q, full=False):
    a = z[q]
    t = y[q]
    e = a - t
    assert len(e) and np.isfinite(e).all() and a.min() >= 0
    r = dict(
        npx=len(e),
        sse=e @ e,
        rmse=np.sqrt(e @ e / len(e)),
        mae=abs(e).mean(),
        bias=e.mean(),
        truth=t.mean(),
        pred=a.mean(),
        peakerr=abs(a.max() - t.max()),
        true_peak=t.max(),
        peak=a.max(),
        ratio=a.max() / t.max() if t.max() > 1e-8 else np.nan,
    )
    for h in cfg["thresholds"] if full else [5]:
        sel = t >= h
        if sel.any():
            r.update(
                {
                    k + str(h): val
                    for k, val in dict(
                        true=t[sel].mean(),
                        pred=a[sel].mean(),
                        mae=abs(e[sel]).mean(),
                        bias=e[sel].mean(),
                        pixels=sel.sum(),
                    ).items()
                }
            )
    if full:
        low = t < 1
        r.update(
            weak_mae=mean(abs(e[low])),
            weak_pred=mean(a[low]),
            zero_pred=mean(a[t == 0]),
            false5=mean(a[low] >= 5),
            false_area=((t < 5) & (a >= 5)).mean(),
            false_count=((t < 5) & (a >= 5)).sum(),
        )
    return r


def centres(y, z, q, c):
    a, strength = center(y, q, c)
    p, _ = center(z, q, c)
    u = np.isfinite(a + p)
    v = u & (strength >= 0.2)
    e = p - a
    adj = u[1:] & u[:-1]
    d = abs(np.diff(e))
    t = abs(np.arange(1, 16) * 0.5 - 4)
    return dict(
        center=mean(abs(e[u])),
        center_bias=mean(e[u]),
        trend=mean(d[adj]),
        cr=corr(a[v], p[v]),
        trend_mid=mean(d[adj & (t <= 1)]),
        trend_edge=mean(d[adj & (t >= 3)]),
        bins=u.sum(),
        links=adj.sum(),
    )


def peak_counts(a):
    params = cfg["peak"]
    p = gaussian_filter1d(a, params["smoothing_sigma_rows"])
    return np.array(
        [
            len(
                find_peaks(p, prominence=s * p.max(), distance=params["spacing_rows"])[
                    0
                ]
            )
            for s in params["prominence"]
        ]
    )


def eligible_profiles(y, q, allpred):
    return (
        (q.sum(0) >= cfg["min_points"])
        & (np.where(q, y, 0.0).sum(0) >= cfg["profile_floor"])
        & (np.where(q, allpred, 0.0).sum(1).min(0) >= cfg["profile_floor"])
    )


def structure(y, z, q, c, valid, match=False):
    r = {}
    valid = valid.copy()
    yz = np.where(q, y, 0.0)
    zz = np.where(q, z, 0.0)
    counts = q.sum(0)
    t = yz.sum(0)
    p = zz.sum(0)
    eps = cfg["profile_floor"]
    if not match:
        r.update(centres(y, z, q, c))
        r.update(spatial(y, z, q))
        pos = counts > 0
        r.update(
            columns=pos.sum(),
            sparse=((counts <= 3) & pos).sum(),
            dense=(counts >= 8).sum(),
            excluded=pos.sum() - valid.sum(),
            dark=((t < eps) & (p < eps) & pos).sum(),
            true_active=(t >= eps).sum(),
            pred_active=(p >= eps).sum(),
            miss_zero=((p == 0) & (t >= eps)).sum(),
            miss_dim=((p < eps) & (t >= eps)).sum(),
            spurious=((p >= eps) & (t < eps)).sum(),
            zero_support=((p == 0) & pos).sum(),
        )
    r["profiles"] = valid.sum()
    if not valid.any():
        return r
    x = yz[:, valid]
    a = zz[:, valid]
    x = x / x.sum(0)
    a = a / a.sum(0)
    bias = lat @ a - lat @ x
    peak = lat[np.argmax(a, 0)] - lat[np.argmax(x, 0)]
    r.update(
        cos=np.mean((x * a).sum(0) / np.sqrt((x * x).sum(0) * (a * a).sum(0))),
        tv=abs(x - a).sum(0).mean() / 2,
        w1=np.mean(np.diff(lat) @ abs(np.cumsum(x - a, axis=0)[:-1])),
        raw_center=abs(bias).mean(),
        raw_bias=bias.mean(),
        peak_lat=abs(peak).mean(),
        peak_bias=peak.mean(),
    )
    if match:
        return r
    mu = np.full(96, np.nan)
    mu[valid] = bias
    r.update(
        raw_trend=np.nanmean(abs(mu - np.roll(mu, 1))), raw_cr=corr(lat @ a, lat @ x)
    )
    width = []
    peaks = []
    for j in np.flatnonzero(valid):
        ids = np.flatnonzero(q[:, j])
        if len(ids) < cfg["peak"]["contiguous"] or np.ptp(ids) + 1 != len(ids):
            continue
        u = y[ids, j]
        d = z[ids, j]

        def sd(w):
            w = w / w.sum()
            l = lat[ids]
            return np.sqrt(w @ (l - w @ l) ** 2)

        width.append((sd(u), sd(d)))
        if u.max() >= cfg["peak"]["minimum_peak"]:
            peaks.append((peak_counts(u), peak_counts(d)))
    r.update(width_n=len(width), peaks_n=len(peaks))
    if width:
        a, d = np.array(width).T
        r.update(
            width_true=a.mean(),
            width_pred=d.mean(),
            width_mae=abs(d - a).mean(),
            width_bias=(d - a).mean(),
        )
    if peaks:
        for j, label in enumerate(["15", "25", "35"]):
            a, d = np.array(peaks)[:, :, j].T
            r.update(
                {
                    "multi_true" + label: (a > 1).mean(),
                    "multi_pred" + label: (d > 1).mean(),
                    "multi_missed" + label: mean(d[a > 1] < 2),
                    "single_true" + label: (a == 1).mean(),
                    "single_pred" + label: (d == 1).mean(),
                    "count_mae" + label: abs(a - d).mean(),
                }
            )
    for n, key in [(1, "gradient"), (2, "fine")]:
        m = q.copy()
        for j in range(1, n + 1):
            m &= np.roll(q, j, axis=0)
        m = m[n:] & valid
        e = abs(np.diff(y, n=n, axis=0)[m])
        f = abs(np.diff(z, n=n, axis=0)[m])
        if e.sum() > 1e-9:
            r[key] = f.sum() / e.sum()
    return r


def slim(q):
    r = np.zeros_like(q)
    for j in np.flatnonzero(q.sum(0) >= 16):
        idx = np.flatnonzero(q[:, j])
        r[idx[np.rint(np.linspace(0, len(idx) - 1, 16)).astype(int)], j] = True
    return r


def parts(q, v, c):
    d = abs((mlt - c + 12) % 24 - 12)
    near = abs((mlt[:, None] - mlt[v.any(0)] + 12) % 24 - 12).min(1)
    masks = {
        "centre": d <= 1,
        "edge": d >= 3,
        "day": (mlt >= 9) & (mlt < 15),
        "night": (mlt >= 21) | (mlt < 3),
        "sparse": q.sum(0) <= 3,
    }
    for i, (x, y) in enumerate(zip([0, 0.5, 1, 2, 3, 4], [0.5, 1, 2, 3, 4, np.inf])):
        masks["r" + str(i)] = (near > x) & (near <= y)
    return {n: q & m for n, m in masks.items() if (q & m).any()}


def case(job):
    k, i = job
    data = cohort(k)
    y = data["y"][i].astype(float)
    v = data["v"][i]
    c = data["c"][i]
    t = data["t"][i]
    q = data["target"][i] & b[:, None]
    fs = sources(data, i)
    allpred = np.concatenate(list(fs.values()))
    valid = eligible_profiles(y, q, allpred)
    sub = slim(q)
    matched = eligible_profiles(y, sub, allpred)
    geo = parts(q, v, c)
    cv = list(cross_masks(q))
    meta = dict(
        group=k,
        case=i,
        date=str(utc(t).date()),
        ok=data["ok"][i],
        kp=kp(t),
        level=y[q].max(),
    )
    outrows = []
    glist = []

    def add(scope, stage, vals):
        outrows.append(dict(**meta, model=m, seed=s, scope=scope, stage=stage, **vals))

    gdata = dict(np.load(tmp / f"gain_{k}_{i}.npz"))
    for m, arr in fs.items():
        for s, field in enumerate(arr):
            f = field.astype(float)

            def get(j):
                prefix = f"{m}_{s}_{j}_"
                return {
                    n[len(prefix) :]: g
                    for n, g in gdata.items()
                    if n.startswith(prefix)
                }

            gains = get(0)
            pred = {n: f * g for n, g in gains.items()}
            vals = {n: flux(y, z, q, True) for n, z in pred.items()}
            e = {n: d["sse"] for n, d in vals.items()}
            zero = (np.where(q, f, 0.0).max(0) == 0) & q.any(0)
            for n, z in pred.items():
                a = vals[n]
                if n == "O0":
                    a.update(structure(y, z, q, c, valid))
                    if e[n] > 1e-12:
                        a.update(
                            global_frac=(e[n] - e["O1U"]) / e[n],
                            sector_frac=(e["O1U"] - e["O2U"]) / e[n],
                            column_frac=(e["O2U"] - e["O3U"]) / e[n],
                            resid=e["O3U"] / e[n],
                            removable=1 - e["O3U"] / e[n],
                            cap2=(e["O2C"] - e["O2U"]) / e[n],
                            cap3=(e["O3C"] - e["O3U"]) / e[n],
                        )
                    a.update(
                        sse_cap2=e["O2C"] - e["O2U"],
                        sse_cap3=e["O3C"] - e["O3U"],
                        zero_mass=(y[q & zero] ** 2).sum(),
                    )
                    add("thin16", n, structure(y, z, sub, c, matched, True))
                else:
                    a.update(centres(y, z, q, c))
                    g = gains[n][q.any(0) & ~zero]
                    if len(g):
                        glist.append((k, m, n, g[:1] if n.startswith("O1") else g))
                add("full", n, a)
                if n in ["O0", "O1U", "O2U", "O3U", "O3C"]:
                    for tag, mask in geo.items():
                        add(tag, n, flux(y, z, mask, tag == "night"))
            safe, shifted = shift(y, f, v, q)
            for n in ["O0", "O1U", "O2C", "O2U", "O3C", "O3U"]:
                add("safe", n, flux(y, pred[n], safe, True))
            worst = flux(y, pred["O3U"], safe)["sse"]
            for n, (z, deg) in shifted.items():
                info = flux(y, z, safe, True)
                meaningful = (
                    np.where(safe, y, 0.0).sum(0)[safe.any(0)] >= cfg["profile_floor"]
                )
                info.update(
                    offset=mean(abs(deg[meaningful])),
                    at_limit=mean(abs(deg[meaningful]) == 5),
                    **centres(y, z, safe, c),
                )
                assert info["sse"] <= worst + 1e-6
                add("safe", n, info)
            for h in [5, 10]:
                high = q & (y >= h)
                cols = high.any(0)
                if not cols.any():
                    continue
                mask = q & cols
                fac = project(f, y, high)
                for name, z in {
                    **{n: pred[n] for n in ["O0", "O1U", "O2U", "O3U"]},
                    "High": f * fac,
                }.items():
                    info = flux(y, z, mask, True)
                    info.update(
                        highcols=cols.sum(),
                        blocked=(cols & (np.where(high, f, 0.0).max(0) == 0)).sum(),
                    )
                    add("high" + str(h), name, info)
            if cv:
                cvq = np.zeros_like(q)
                oof = {k0: np.zeros_like(y) for k0 in gains}
                for j, (train, test) in enumerate(cv, 1):
                    assert not np.any((train | cvq) & test)
                    cvq |= test
                    for n, g in get(j).items():
                        oof[n][test] = (f * g)[test]
                ref = gains if np.array_equal(q, cvq) else sectors(y, f, cvq)[0]
                for n, z in oof.items():
                    add(
                        "cv", n, dict(cv_cols=cvq.any(0).sum(), **flux(y, z, cvq, True))
                    )
                    add("same", n, flux(y, f * ref[n], cvq, True))
    return outrows, glist


def run():
    rows = []
    gain = []
    jobs = [(k, i) for k, n in cfg["cohorts"].items() for i in range(n)]
    with Pool(10) as pool:
        for j, (a, g) in enumerate(pool.imap(case, jobs)):
            rows.extend(a)
            gain.extend(g)
            if j % 20 == 0:
                print(j, len(rows), flush=True)
    for i in np.where(load("ssusi")["ok"])[0]:
        data = cohort("ssusi")
        y = data["y"][i].astype(float)
        q = data["target"][i] & b[:, None]
        t = data["t"][i]
        for m, fs in actual(data, i).items():
            for s, z in enumerate(fs):
                rows.append(
                    dict(
                        group="ssusi",
                        case=i,
                        date=str(utc(t).date()),
                        ok=True,
                        kp=kp(t),
                        level=y[q].max(),
                        model=m,
                        seed=s,
                        scope="full",
                        stage="O0",
                        **flux(y, z.astype(float), q, True),
                    )
                )
    raw = pd.DataFrame(rows)
    keys = ["group", "case", "model", "seed", "scope"]
    baseline = raw[raw.stage == "O0"].set_index(keys).sse
    ref = baseline.reindex(pd.MultiIndex.from_frame(raw[keys])).values
    raw["relative_sse"] = raw.sse / np.where(ref > 1e-12, ref, np.nan)
    agg = (
        raw.groupby(
            ["group", "case", "date", "ok", "kp", "level", "model", "scope", "stage"],
            as_index=False,
        )
        .mean(numeric_only=True)
        .drop(columns="seed")
    )
    agg.to_pickle(tmp / "cases.pkl")
    raw[raw.scope == "full"].to_pickle(tmp / "seeds.pkl")
    pd.DataFrame(gain, columns=["group", "model", "stage", "gain"]).to_pickle(
        tmp / "gain.pkl"
    )
    print("done", len(agg))


if __name__ == "__main__":
    run()
