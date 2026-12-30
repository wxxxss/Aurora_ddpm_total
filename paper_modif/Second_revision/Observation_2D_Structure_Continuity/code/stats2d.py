"""Matched UTC cluster intervals. Counts are within-case summaries only."""

from sources2d import np, pd, cache, root, config, methods
from aggregate_boundary import weights, quant

key = ["sat", "kind", "model", "case", "date", "method"]
primary = ["position", "direction", "spread", "recovery", "rmse", "core"]
extras = [
    "center",
    "w1",
    "anomaly",
    "trend",
    "core_trend",
    "centre05",
    "width",
    "slope",
    "gradient",
    "jump",
    "energy",
    "extension",
    "angle_jump",
    "width_jump",
    "bend",
    "turn_error",
    "lost",
    "false",
    "bad_width",
    "misplaced",
    "wrong_angle",
]
metrics = (
    primary + extras + [h + str(i) for h in ["pos", "wid", "dir"] for i in range(4)]
)
pairs = [(h, "M0") for h in methods] + [
    ("D3", "B2"),
    ("D3", "O-D3"),
    ("M0", "O"),
    ("O-D3", "O"),
    ("D2", "D1"),
    ("D3", "D2"),
    ("D3", "D1"),
]


def compare(a, r, dates, h):
    x, y = a.mean(1), r.mean(1)
    keep = np.isfinite(x + y)
    if not keep.any():
        return
    dates = dates[keep]
    w = weights(tuple(dates))
    assert len(w) == 10000
    x, y = x[keep], y[keep]
    sign = 1 if h in ["recovery", "effective", "q_effect", "increment"] else -1
    d = sign * (x - y)
    g = w @ d
    lo, hi = quant(g)
    perseed = sign * (a[keep] - r[keep]).mean(0)
    days = np.unique(dates)
    loo = (
        np.array([d[dates != s].mean() for s in days])
        if len(days) > 1
        else np.array([np.nan])
    )
    rel = 100 * g / np.where(w @ y > 1.0e-10, w @ y, np.nan)
    pl, ph = quant(rel) if np.isfinite(rel).any() else (np.nan, np.nan)
    return dict(
        metric=h,
        value=x.mean(),
        reference=y.mean(),
        gain=d.mean(),
        lo=lo,
        hi=hi,
        pct=100 * d.mean() / y.mean() if y.mean() > 1e-10 else np.nan,
        pct_lo=pl,
        pct_hi=ph,
        wins=(d > 1e-10).sum(),
        losses=(d < -1e-10).sum(),
        n=len(d),
        dates=len(days),
        seeds_plus=(perseed > 1e-10).sum(),
        seeds_minus=(perseed < -1e-10).sum(),
        loo_min=loo.min(),
        loo_max=loo.max(),
    )


def main():
    df = pd.read_pickle(cache / "scores.pkl").sort_values(key + ["seed"])
    diag = pd.read_pickle(cache / "diagnostics.pkl")
    df.groupby(key).mean(numeric_only=True).to_pickle(cache / "means.pkl")
    rows = []
    for (s, k, m), group in df.groupby(key[:3]):
        if k == "natural":
            continue
        meta = dict(sat=s, kind=k, model=m)
        dates = group[group.method == "M0"].date.values[::5]
        ids = group[group.method == "M0"].case.values[::5]
        d = diag[(diag.sat == s) & (diag.kind == k) & (diag.model == m)]
        values = {
            h: g[metrics].values.reshape(len(ids), 5, -1)
            for h, g in group.groupby("method")
        }
        for h, ref in pairs:
            masks = {"all": np.ones(len(ids), bool)}
            if h in ["D1", "D2", "D3"] and ref == "M0":
                masks["Q_changed"] = (
                    d[d.method == h].groupby("case").q_effect.max().loc[ids].to_numpy()
                    > 0
                )
                masks["applied"] = (
                    d[d.method == h].groupby("case").effective.max().loc[ids].to_numpy()
                    > 0
                )
            for subset, mask in masks.items():
                for j, name in enumerate(metrics):
                    if subset != "all" and name not in primary:
                        continue
                    x = compare(
                        values[h][mask, :, j],
                        values[ref][mask, :, j],
                        dates[mask],
                        name,
                    )
                    if x:
                        rows.append(dict(**meta, method=h, ref=ref, subset=subset, **x))
        for h in ["D1", "D2", "D3"]:
            a = d[d.method == h].sort_values(["case", "seed"])
            for name in ["effective", "q_effect", "increment"]:
                x = a[name].values.reshape(-1, 5) * 100.0
                rows.append(
                    dict(
                        **meta,
                        method=h,
                        ref="zero",
                        subset="all",
                        **compare(x, np.zeros_like(x), dates, name)
                    )
                )
        weights.cache_clear()
    table = pd.DataFrame(rows)
    table.to_pickle(cache / "paired.pkl")
    focus = (table.model == table.sat.map(config["primary"])) & table.kind.isin(
        ["main", "irregular"]
    )
    use = (
        (table.ref.eq("M0") & table.method.ne("M0"))
        | ((table.method == "D3") & table.ref.isin(["O-D3", "B2"]))
        | ((table.method == "O-D3") & (table.ref == "O"))
    )
    public = table[
        focus
        & use
        & table.metric.isin(primary + ["w1", "trend"])
        & table.subset.eq("all")
        & (table.dates >= 10)
    ]
    cols = [
        "sat",
        "kind",
        "model",
        "method",
        "ref",
        "metric",
        "value",
        "reference",
        "gain",
        "lo",
        "hi",
        "pct",
        "wins",
        "n",
        "dates",
        "seeds_plus",
        "loo_min",
        "loo_max",
    ]
    public[cols].to_csv(
        root / "results/main_aggregates.csv", index=False, float_format="%.8g"
    )
    print(len(table), len(public), public.dates.min())


if __name__ == "__main__":
    main()
