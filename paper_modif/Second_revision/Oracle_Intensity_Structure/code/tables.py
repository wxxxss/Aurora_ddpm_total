"""Oracle diagnostic using held-out truth. Not an operational prediction.
All confidence intervals resample UTC dates, never pixels or diffusion seeds.
"""

from inputs import *
from functools import lru_cache


@lru_cache(80)
def weights(dates):
    d, i = np.unique(dates, return_inverse=True)
    w = (
        np.random.default_rng(cfg["seed"])
        .multinomial(len(d), np.full(len(d), 1 / len(d)), cfg["bootstrap"])[:, i]
        .astype(float)
    )
    return w / w.sum(1)[:, None]


def interval(a):
    return np.percentile(a, [2.5, 97.5])


def comparison(a, d, name, metric):
    frame = pd.concat([a[["date", metric]], d[metric].rename("ref")], axis=1).dropna()
    if frame.empty:
        return
    w = weights(tuple(frame.date))
    x = frame[metric].values
    y = frame.ref.values
    s = 1 if metric in ["cos", "dice5", "dice10", "cr"] else -1
    delta = x - y
    lo, hi = interval(w @ delta)
    dist = lambda m: s * m
    if metric in ["bias", "bias5"]:
        dist = lambda m: -abs(m)
    u = w @ x
    r = w @ y
    pct = 100 * (dist(u) - dist(r)) / np.maximum(abs(r), 1.0e-15)
    pl, ph = interval(pct) if abs(r).min() > 1.0e-8 else [np.nan] * 2
    imp = (
        100 * (dist(x.mean()) - dist(y.mean())) / abs(y.mean())
        if abs(y.mean()) > 1e-8
        else np.nan
    )
    remove = (
        [delta[frame.date.values != t].mean() for t in frame.date.unique()]
        if frame.date.nunique() > 1
        else [np.nan]
    )
    return dict(
        pair=name,
        metric=metric,
        n=len(x),
        dates=frame.date.nunique(),
        new=x.mean(),
        base=y.mean(),
        delta=delta.mean(),
        lo=lo,
        hi=hi,
        improve=imp,
        pct_lo=pl,
        pct_hi=ph,
        wins=(dist(x) > dist(y)).sum(),
        loo_min=min(remove),
        loo_max=max(remove),
    )


def decomp(frame):
    z = frame.pivot(index="case", columns="stage", values="sse")
    a = frame[frame.stage == "O0"].sort_values("case")
    r = {}
    for metric, left, right in [
        ("global_frac", "O0", "O1U"),
        ("sector_frac", "O1U", "O2U"),
        ("column_frac", "O2U", "O3U"),
        ("resid", "O3U", None),
        ("cap2", "O2C", "O2U"),
        ("cap3", "O3C", "O3U"),
        ("removable", "O0", "O3U"),
    ]:
        v = a.dropna(subset=[metric])
        x = v[metric].values
        if len(x) == 0:
            continue
        dates = v.date.values
        r[metric] = x.mean()
        r[metric + "_median"] = np.median(x)
        r[metric + "_pooled"] = (
            z[left].sum() - (z[right].sum() if right else 0)
        ) / z.O0.sum()
        r[metric + "_lo"], r[metric + "_hi"] = interval(weights(tuple(dates)) @ x)
        if len(np.unique(dates)) > 1:
            loo = [x[dates != d].mean() for d in np.unique(dates)]
            r[metric + "_loo_min"] = min(loo)
            r[metric + "_loo_max"] = max(loo)
    r.update(
        n=len(a),
        dates=a.date.nunique(),
        valid=a.resid.count(),
        pixels=a.npx.sum(),
        zero_sse=a.zero_mass.sum() / z.O0.sum(),
        total_sse=z.O0.sum(),
        cap2_sse=a.sse_cap2.sum(),
        cap3_sse=a.sse_cap3.sum(),
    )
    return r


def write_csv(frame, name):
    frame.insert(0, "notice", notice)
    frame.to_csv(out / (name + ".csv"), float_format="%.7g", index=False)


def run():
    data = pd.read_pickle(tmp / "cases.pkl")
    assert data[data.scope == "full"].rmse.notna().all()
    check = json.loads((tmp / "checks.json").read_text())
    for k in cfg["cohorts"]:
        s = data[(data.group == k) & (data.scope == "full") & (data.stage == "O0")]
        for name, ref in check[k]["ref"].items():
            m = name[-1]
            mask = s.model == m
            if not name.startswith("all_"):
                mask &= s.ok
            assert np.isclose(s[mask].rmse.mean(), ref, atol=1.0e-6)
    cases = data[
        (data.scope == "full")
        | ((data.scope == "safe") & data.stage.isin(["O4", "shared"]))
        | ((data.scope == "cv") & data.stage.isin(["O3U", "O2C"]))
    ]
    cols = "group case model scope stage ok npx rmse mae bias mae5 bias5 pred10 peakerr ratio center cos tv w1 width_mae peak_lat dice5 global_frac sector_frac column_frac resid offset".split()
    write_csv(cases[cols].copy(), "case_metrics")
    primary = data[(data.model.isin(list("AHO")))]
    d = [primary]
    for k in ["ssusi", "polar"]:
        z = data[(data.group == k) & (data.scope == "full")]
        for label, mask in [
            ("common", z.ok),
            ("quiet", z.kp <= 3),
            ("midpeak", (z.level >= 5) & (z.level < 15)),
            ("quiet_mid", (z.kp <= 3) & (z.level >= 5) & (z.level < 15)),
        ]:
            if label != "common":
                mask &= z.model.isin(list("AHO"))
            d.append(z[mask].assign(group=k + "_" + label))
    df = pd.concat(d)
    df = df[
        ~(
            df.group.str.endswith(("_quiet", "_midpeak", "_quiet_mid"))
            & (df.stage != "O0")
        )
    ]
    summary = []
    paired = []
    de = []
    for (group, scope), sub in df.groupby(["group", "scope"]):
        tabs = {}
        for (model, stage), block in sub.groupby(["model", "stage"]):
            tabs[model + "_" + stage] = block.set_index("case")
            vals = (
                block.drop(columns=["case", "ok", "kp", "level"])
                .mean(numeric_only=True)
                .dropna()
                .to_dict()
            )
            for m in [
                "npx",
                "profiles",
                "sparse",
                "columns",
                "dense",
                "excluded",
                "pred_active",
                "true_active",
                "miss_zero",
                "miss_dim",
                "dark",
                "spurious",
                "zero_support",
                "width_n",
                "peaks_n",
                "pixels5",
                "pixels10",
                "highcols",
                "blocked",
                "cv_cols",
                "false_count",
            ]:
                if m in vals:
                    vals[m] = block[m].sum()
            for m in [
                "relative_sse",
                "rmse",
                "mae5",
                "pred10",
                "peakerr",
                "w1",
                "cos",
                "center",
                "cr",
                "trend",
                "peak_lat",
                "width_mae",
                "gradient",
                "fine",
                "dice5",
                "multi_true25",
                "profiles",
                "weak_mae",
                "zero_pred",
                "trend_mid",
                "trend_edge",
            ]:
                if m in vals:
                    x = block.dropna(subset=[m])
                    vals["n_" + m] = len(x)
                    if m in [
                        "relative_sse",
                        "rmse",
                        "mae5",
                        "peakerr",
                        "w1",
                        "cos",
                        "center",
                        "width_mae",
                        "dice5",
                    ]:
                        vals[m + "_median"] = x[m].median()
                        if scope in ["full", "safe", "cv", "same", "night"]:
                            vals[m + "_lo"], vals[m + "_hi"] = interval(
                                weights(tuple(x.date)) @ x[m].values
                            )
            for m in ["gradient", "fine", "ratio"]:
                if m in vals:
                    vals[m + "_med"] = block[m].median()
            vals["rmse_q90"] = (
                block.rmse.quantile(0.9) if block.rmse.notna().any() else np.nan
            )
            summary.append(
                dict(
                    group=group,
                    scope=scope,
                    model=model,
                    stage=stage,
                    n=len(block),
                    dates=block.date.nunique(),
                    **vals
                )
            )
        if scope == "full" and "A_O3U" in tabs:
            for m, z in sub.groupby("model"):
                if m in "AHO":
                    de.append(dict(group=group, model=m, **decomp(z)))

        def pairs(i, j, metrics):
            if i not in tabs or j not in tabs:
                return
            for metric in metrics.split():
                result = comparison(tabs[i], tabs[j], i + "-" + j, metric)
                if result:
                    paired.append(dict(group=group, scope=scope, **result))

        if scope in ("cv", "same"):
            for model in "AHO":
                for stage in ("O1U", "O2U", "O3U"):
                    pairs(model + "_" + stage, model + "_O0", "rmse")
        if scope == "full":
            for m, n in [("A", "O"), ("H", "O"), ("A", "H")]:
                pairs(
                    m + "_O0",
                    n + "_O0",
                    "rmse mae5 center peak_lat cr trend width_mae cos tv w1 dice5 dice10",
                )
                pairs(m + "_O3U", n + "_O3U", "rmse mae5")
            for m in "AHO":
                for x, y in [
                    ("O1U", "O0"),
                    ("O2U", "O1U"),
                    ("O3U", "O2U"),
                    ("O3U", "O0"),
                    ("O2C", "O0"),
                    ("O2U", "O2C"),
                    ("O3U", "O3C"),
                ]:
                    pairs(m + "_" + x, m + "_" + y, "rmse mae mae5 peakerr")
            if group == "ssusi_common":
                for m in "BDX":
                    for j in ["A_O2C", "A_O0"]:
                        pairs(m + "_O0", j, "rmse mae mae5 bias5 peakerr")
        if scope == "safe":
            for m in "AHO":
                for n in ["O4", "shared"]:
                    pairs(m + "_" + n, m + "_O3U", "rmse mae5 peakerr")
        if scope == "cv":
            pairs("A_O3U", "A_O0", "mae5")
        if scope in ["night", "centre", "edge"]:
            pairs("A_O3U", "A_O0", "rmse mae5")
        if scope.startswith("high"):
            pairs("A_High", "A_O3U", "rmse mae5 weak_mae")
    gain = []
    for (k, m, n), a in pd.read_pickle(tmp / "gain.pkl").groupby(
        ["group", "model", "stage"]
    ):
        g = np.concatenate(a.gain.values)
        gain.append(
            dict(
                group=k,
                model=m,
                stage=n,
                gain_count=len(g),
                gain_p50=np.median(g),
                gain_p90=np.percentile(g, 90),
                gain_p95=np.percentile(g, 95),
                gain_p99=np.percentile(g, 99),
                gain_max=g.max(),
                gain_gt2=(g > 2).mean(),
                gain_gt5=(g > 5).mean(),
                gain_gt12=(g > 12 + 1e-6).mean(),
            )
        )
    frame = pd.DataFrame(summary).merge(
        pd.DataFrame(gain).assign(scope="full"), how="left"
    )
    for v, n in [
        (frame, "summary"),
        (pd.DataFrame(paired), "paired"),
        (pd.DataFrame(de), "decomposition"),
    ]:
        print(n, len(v))
        write_csv(v, n)


if __name__ == "__main__":
    run()
