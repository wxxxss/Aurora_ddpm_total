"""Equal-case means and paired UTC-date cluster bootstrap."""

from functools import lru_cache
import numpy as np
import pandas as pd
from boundary_data import work, root, cfg


@lru_cache(None)
def weights(dates):
    _, inv = np.unique(dates, return_inverse=True)
    n = inv.max() + 1
    rng = np.random.default_rng(73133)
    draws = rng.integers(n, size=(cfg["bootstrap"], n))
    counts = np.stack([np.bincount(x, minlength=n) for x in draws])[:, inv]
    return counts / counts.sum(1)[:, None]


def quant(x):
    return np.nanpercentile(x, [2.5, 97.5])


def paired(a, r, metric):
    z = a[["date", metric]].join(r[metric].rename("ref")).dropna()
    if not len(z):
        return None
    w = weights(tuple(z.date))
    x, y = z[metric].values, z.ref.values
    sign = 1 if metric.startswith(("dice", "cos")) else -1
    d = sign * (x - y)
    lo, hi = quant(w @ d)
    pct = 100 * d.mean() / y.mean() if y.mean() > 1e-10 and (y >= 0).all() else np.nan
    pp = 100 * (w @ d) / np.where((w @ y) > 1e-10, w @ y, np.nan)
    pl, ph = quant(pp) if np.isfinite(pp).any() else (np.nan, np.nan)
    return dict(
        metric=metric,
        value=x.mean(),
        reference=y.mean(),
        gain=d.mean(),
        lo=lo,
        hi=hi,
        pct=pct,
        pct_lo=pl,
        pct_hi=ph,
        wins=(d > 0).sum(),
        n=len(d),
        dates=z.date.nunique(),
    )


def main():
    raw = pd.concat(
        [pd.read_pickle(work / (n + "_metrics.pkl")) for n in ["main", "irregular"]],
        ignore_index=True,
    )
    by = ["sat", "kind", "model", "case", "method", "date"]
    case = raw.groupby(by, as_index=False).mean(numeric_only=True).drop(columns="seed")
    case.to_pickle(work / "cases.pkl")
    summary = []
    pairs = []
    audit = []
    met = "centre05 centre1 slope turn curvature step ridge ridge_slope width grad_distance width_ratio width_step gradient jump jump_display rmse mae bias core center w1 anomaly trend dice5 mae5 zero_false1 weak_mae missing_area strong_area integral_bias missing_flux break_0.2 false_0.2 break_0.1 false_0.1 break_0.4 false_0.4 natural_center_jump natural_width_jump peak_lat multi_pred25 multi_true25 count_mae25".split()
    for (sat, kind, label), data in case.groupby(by[:3]):
        meta = dict(sat=sat, kind=kind, model=label)
        bym = {m: d.set_index("case").sort_index() for m, d in data.groupby("method")}
        for method, a in bym.items():
            for h in met:
                z = a[["date", h]].dropna()
                if not len(z):
                    continue
                mu = z[h].mean()
                lo, hi = quant(weights(tuple(z.date)) @ z[h].values)
                summary.append(
                    dict(
                        **meta,
                        method=method,
                        metric=h,
                        value=mu,
                        lo=lo,
                        hi=hi,
                        n=len(z),
                        dates=z.date.nunique()
                    )
                )
            for (
                h
            ) in "retained released release_fraction kept_fraction original_zero original_weak released_zero released_weak modified obs_delta release_mae release_bias false1 false5 obs_flux_delta obs_area_added overlap_rmse anchors mutated directions truth_width pred_width grad_sup guard_proxy".split():
                z = a[h].dropna()
                if not len(z):
                    continue
                row = dict(
                    **meta,
                    method=method,
                    metric=h,
                    value=z.mean(),
                    n=len(z),
                    dates=a.loc[z.index].date.nunique()
                )
                if h in ["anchors", "mutated", "directions"]:
                    row.update(fraction_positive=(z > 0).mean())
                audit.append(row)
            refs = ["M0"]
            if method == "M1rest":
                refs += ["M1raw"]
            if method in ["S1", "S2", "S3", "S4"]:
                refs += ["M3", "O3"]
            if method in ["S2", "S3", "S4"]:
                refs += ["S" + str(int(method[-1]) - 1)]
            if method == "O3":
                refs += ["O"]
            for ref in refs:
                if ref == method or ref not in bym:
                    continue
                for h in met:
                    z = bym[ref]
                    if method in ["M3short", "M3long"]:
                        sel = raw[
                            (raw.sat == sat)
                            & (raw.kind == kind)
                            & (raw.model == label)
                            & (raw.method == ref)
                            & (raw.seed == 8711)
                        ]
                        z = sel.set_index("case")
                    val = paired(a, z, h)
                    if val:
                        pairs.append(dict(**meta, method=method, baseline=ref, **val))
    X = pd.DataFrame(summary)
    P = pd.DataFrame(pairs)
    A = pd.DataFrame(audit)
    for n, d in [("summary", X), ("paired", P), ("mask_audit", A)]:
        d.to_pickle(work / (n + ".pkl"))
    pub = X[X.dates >= 10]
    keys = [
        "centre05",
        "centre1",
        "slope",
        "width",
        "gradient",
        "core",
        "turn",
        "ridge",
        "width_step",
    ]
    tests = P[P.dates >= 10]
    out = root / "results"
    for n, d in [
        ("summary", pub),
        ("paired", tests),
        ("boundary", tests[tests.metric.isin(keys)]),
        ("mask_audit", A[(A.dates >= 10) | (A.kind == "natural")]),
    ]:
        d.to_csv(out / (n + ".csv"), index=False, float_format="%.7g")


if __name__ == "__main__":
    main()
