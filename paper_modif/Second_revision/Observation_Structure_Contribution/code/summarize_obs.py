"""Equal-case paired contrasts, with UTC dates as bootstrap sampling units."""

from functools import lru_cache
import pandas as pd
import numpy as np
from validate import main, work, root, cfg, seeds

out = root / "results"
higher = {"cos", "dice5", "dice10", "cr"}
primary = cfg["primary"]
key = primary + "rmse dice5".split()
pairs = cfg["contrasts"] + ["U0-O", "C0-O", "U-C"]
scores = (
    key
    + " mae bias mae5 peak_lat width_mae tv cos dice10 count_mae25 center_rmse cr anom_mae offset2 shape2 mse position active_anom".split()
)
counts = "npx columns eligible profiles possible_zero zero_support miss_zero miss_dim true_active true_bins bins missing_bins common_lost links width_n peaks_n".split()
extra = "width_pred width_true multi_true25 multi_pred25 multi_missed25 count_mae15 count_mae35 amplitude center_bias change closer farther resolved direction wrong under over aligned_gain cross cost net".split()


@lru_cache(128)
def weights(days):
    _, i = np.unique(days, return_inverse=True)
    n = max(i) + 1
    ix = np.random.default_rng(cfg["random_state"]).integers(
        0, n, (cfg["bootstrap"], n)
    )
    w = np.stack([np.bincount(row, minlength=n) for row in ix])[:, i]
    return w / w.sum(1)[:, None]


def ci(x):
    return np.nanpercentile(x, [2.5, 97.5])


def stats(days, x, y=None, sign=1):
    w = weights(tuple(days))
    r = dict(n=len(x), dates=len(set(days)), value=x.mean())
    boot = w @ x
    if y is None:
        r["lo"], r["hi"] = ci(boot)
        return r
    gain = sign * (x - y)
    r.update(base=y.mean(), gain=gain.mean(), wins=(gain > 0).sum())
    base = w @ y
    r["lo"], r["hi"] = ci(sign * (boot - base))
    if y.mean() > 1e-10 and y.min() >= 0:
        r["pct"] = 100 * gain.mean() / y.mean()
        r["pct_lo"], r["pct_hi"] = ci(
            100 * sign * (boot - base) / np.where(base > 1e-10, base, np.nan)
        )
    if r["dates"] > 1:
        loo = [gain[days != d].mean() for d in set(days)]
        r.update(loo_min=min(loo), loo_max=max(loo))
    return r


def main_stats():
    raw = pd.read_pickle(work / "metrics.pkl")
    ids = ["group", "mode", "scope", "case", "date", "method"]
    agg = raw.groupby(ids, as_index=False).mean(numeric_only=True).drop(columns="seed")
    agg.to_pickle(work / "cases.pkl")
    summary = []
    paired = []
    decomp = []
    distance = []
    blocks = ["group", "mode", "scope"]
    seed_table = (
        raw[raw.scope == "all"]
        .set_index(["group", "mode", "method", "case", "seed"])
        .sort_index()
    )
    reach = {}
    for (k, mode, scope), g in agg.groupby(blocks):
        full = scope == "all"
        meta = dict(group=k, mode=mode, scope=scope)
        by = {m: x.set_index("case").sort_index() for m, x in g.groupby("method")}
        if full:
            for m, a in by.items():
                for h in scores + extra + counts:
                    x = a[h].dropna()
                    if not len(x):
                        continue
                    r = stats(a.loc[x.index, "date"].values, x.values)
                    if h in counts:
                        r.update(total=x.sum())
                    summary.append(dict(**meta, method=m, metric=h, **r))
        elif scope in ("edge", "core", "middle"):
            for m in ["U", "C"]:
                if m not in by:
                    continue
                for h in extra[7:]:
                    x = by[m][h].dropna()
                    if len(x):
                        summary.append(
                            dict(
                                **meta,
                                method=m,
                                metric=h,
                                **stats(by[m].loc[x.index, "date"].values, x.values)
                            )
                        )
        selected = pairs if full else cfg["contrasts"]
        if mode == "shuffle":
            selected = [
                m + a
                for m in "UC"
                for a in ["-" + m + "0", "-" + m + "s", "s-" + m + "0"]
            ]
        for pair in selected:
            m, ref = pair.split("-")
            if not {m, ref} <= by.keys():
                continue
            a, b = by[m], by[ref]
            for h in scores if full and mode == "seed" else key:
                x = a[h].dropna()
                if not len(x):
                    continue
                assert x.index.equals(b[h].dropna().index), (meta, pair, h)
                y = b.loc[x.index, h]
                sign = 1 if h in higher else -1
                if h == "bias":
                    x, y = x.abs(), y.abs()
                dates = a.loc[x.index, "date"].values
                r = stats(dates, x.values, y.values, sign)
                if h == "cr":
                    for name in ("pct", "pct_lo", "pct_hi"):
                        r.pop(name, None)
                if full and mode == "seed":

                    def series(label):
                        z = (
                            seed_table.loc[(k, mode, label), h]
                            .unstack()
                            .reindex(x.index)
                        )
                        if label == "O":
                            return z.values[:, [0]]
                        return z.values

                    f1, f2 = series(m), series(ref)
                    if h == "bias":
                        f1, f2 = abs(f1), abs(f2)
                    deltas = sign * (f1 - f2).mean(0)
                    r.update(
                        seed_positive=sum(deltas > 0),
                        seed_min=min(deltas),
                        seed_max=max(deltas),
                    )
                if not full:
                    field = dict(
                        center="bins", w1="profiles", trend="links", anomaly="bins"
                    ).get(h, "npx")
                    r.update(support=a.loc[x.index, field].sum(), unit=field)
                    if ref == m + "0":
                        reach[k, m, h, scope] = pd.DataFrame(
                            dict(gain=sign * (x - y), date=a.loc[x.index, "date"])
                        )
                item = dict(
                    **meta, pair=pair, metric="abs_bias" if h == "bias" else h, **r
                )
                (paired if full else distance).append(item)
        if mode != "seed" or not full:
            continue
        for m in "UC":
            if m not in by:
                continue
            for h in key + ["offset2", "shape2", "mse"]:
                a = by[m][h].dropna()
                if not len(a):
                    continue
                p = by[m + "0"].loc[a.index, h]
                s = 1 if h == "dice5" else -1
                obs = s * (a - p)
                r = dict(
                    group=k,
                    model=m,
                    metric=h,
                    n=len(a),
                    dates=by[m].loc[a.index, "date"].nunique(),
                    observed=a.mean(),
                    prior=p.mean(),
                    observation_gain=obs.mean(),
                )
                if "O" in by:
                    o = by["O"].loc[a.index, h]
                    r.update(
                        ovation=o.mean(),
                        prior_difference=s * (p - o).mean(),
                        total_gain=s * (a - o).mean(),
                    )
                    assert np.isclose(
                        r["total_gain"], r["prior_difference"] + r["observation_gain"]
                    )
                if h == "mse":
                    position = (by[m + "0"].offset2 - by[m].offset2).mean()
                    shape = (by[m + "0"].shape2 - by[m].shape2).mean()
                    assert np.isclose(position + shape, obs.mean()) and np.isclose(
                        by[m].net.mean(), obs.mean()
                    )
                    lo, hi = ci(weights(tuple(by[m].date)) @ obs.values)
                    r.update(position_gain=position, shape_gain=shape, lo=lo, hi=hi)
                    if lo * hi > 0 and abs(obs.mean()) > 0.01 * p.mean():
                        r.update(
                            position_pct=100 * position / obs.mean(),
                            shape_pct=100 * shape / obs.mean(),
                        )
                decomp.append(r)
        if "C" in by:
            for h in key + ["mse"]:
                u, c = [(by[m + "0"][h] - by[m][h]).dropna() for m in "UC"]
                s = -1 if h == "dice5" else 1
                r = stats(
                    by["U"].loc[u.index, "date"].values, u.values * s, c.values * s
                )
                paired.append(
                    dict(
                        **meta,
                        pair="gainU-gainC",
                        metric=h,
                        **{z: v for z, v in r.items() if not z.startswith("pct")}
                    )
                )
    for (k, m, h, far), a in reach.items():
        near = {"core": "edge", "r4": "r0", "l4": "l0"}.get(far)
        if not near or (k, m, h, near) not in reach:
            continue
        j = a.join(reach[k, m, h, near].gain.rename("near"), how="inner")
        if len(j):
            r = stats(j.date.values, j.gain.values, j.near.values)
            distance.append(
                dict(
                    group=k,
                    mode="seed",
                    scope=far + "-minus-" + near,
                    pair=m + "-" + m + "0",
                    metric=h,
                    **{z: v for z, v in r.items() if not z.startswith("pct")}
                )
            )
    for name, rows in dict(
        summary=summary, paired=paired, decomposition=decomp, distance=distance
    ).items():
        d = pd.DataFrame(rows)
        d.to_pickle(work / (name + ".pkl"))
        share = d[d.dates >= 10]
        if name == "distance":
            share = share[share.group.isin(main) | share.scope.isin(["core", "edge"])]
        if name == "summary":
            share = share[(share["mode"] == "seed") | share.metric.isin(key)]
        share.to_csv(out / (name + ".csv"), index=False, float_format="%.7g")
        print(name, len(d), len(share))


if __name__ == "__main__":
    main_stats()
