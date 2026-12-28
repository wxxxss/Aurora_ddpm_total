"""Case means with repetitions nested. Paired UTC date cluster intervals."""

from measure import *


def stack(name):
    return pd.concat(
        [
            pd.read_pickle(cache / f"{name}_{k}.pkl")
            for k in groups
            if (cache / f"{name}_{k}.pkl").exists()
        ],
        ignore_index=True,
    )


@lru_cache(None)
def weights(dates):
    d, ix = np.unique(dates, return_inverse=True)
    return (
        np.random.default_rng(9003)
        .multinomial(len(d), np.ones(len(d)) / len(d), size=cfg["bootstrap"])[:, ix]
        .astype(float)
    )


def paired(sub, method, base, metric):
    frame = sub.pivot(index="date_id", columns="method", values=metric)
    if method not in frame or base not in frame:
        return
    frame = frame[[method, base]].dropna()
    if not len(frame):
        return
    a, r = frame.values.T
    dates = tuple(s[:10] for s in frame.index)
    w = weights(dates)
    new = w @ a / w.sum(1)
    old = w @ r / w.sum(1)
    # Signed delta is always method minus reference. For bias, percentage uses absolute mean bias.
    change = lambda x, y: 100 * (abs(y) - abs(x)) / abs(y)
    delta = a.mean() - r.mean()
    lo, hi = np.percentile(new - old, [2.5, 97.5])
    p = change(new, old)
    pl, ph = np.nanpercentile(p, [2.5, 97.5])
    return dict(
        pair=method + "-" + base,
        metric=metric,
        n=len(a),
        dates=len(set(dates)),
        new=a.mean(),
        base=r.mean(),
        delta=delta,
        lo=lo,
        hi=hi,
        improve=change(a.mean(), r.mean()),
        pct_lo=pl,
        pct_hi=ph,
        wins=(abs(a) < abs(r)).sum(),
    )


def summarize():
    data = stack("metrics")
    data["date_id"] = data.date + "_" + data.case.astype(str)
    tables = []
    paired_rows = []

    def record(group, sub, full=False):
        for m, s in sub.groupby("method"):
            vals = (
                s.drop(columns=["case", "eligible", "kp", "speed", "bz", "ec"])
                .mean(numeric_only=True)
                .to_dict()
            )
            for col in ("peak", "grad"):
                vals[col] = s[col].median()
            for n in ("", "1", "2", "5", "10", "cap"):
                valid = s["npix" + n].notna()
                vals["npix" + n] = s["npix" + n].sum()
                vals["n" + n] = valid.sum()
                vals["dates" + n] = s.date[valid].nunique()
            vals.update(
                n_cr=s.cr.count(),
                n_daynight=s.contrast_err.count(),
                n_center=s.center.count(),
                n_weak=(s.ymax < 1).sum(),
                n_anomalous=(s.falsepeak >= 0.5).sum(),
                daynight_r=s.daylevel.corr(s.nightlevel),
                pred_daynight_r=s.daylevel.corr(s.nightpred),
            )
            tables.append(dict(group=group, method=m, **vals))
        if group.startswith("all_"):
            return
        pairs = [
            "D-B",
            "B-A",
            "D-C",
            "D-E",
            "C-B",
            "D-F",
            "B-A1",
            "B-A2",
            "D-H",
            "D-A1",
            "D-A2",
            "D-M",
            "D-G",
            "D-A",
            "X-D",
            "A-H",
            "A-R",
        ]
        for p in pairs if full else pairs[:6]:
            for metric in (
                cfg["metrics"] + ["mae", "bias10", "mae10", "contrast_err"]
                if full
                else ["rmse", "bias5"]
            ):
                result = paired(sub, *p.split("-"), metric)
                if result:
                    paired_rows.append(dict(group=group, **result))

    for (group, region), s in data.groupby(["group", "region"]):
        if region == "overall":
            record("all_" + group, s[s.method.isin(list("AHOIR"))])
            record(group, s[s.eligible], True)
        else:
            record(group + "_" + region, s[s.eligible])
    for key in ["polar", "ssusi"]:
        z = data[(data.group == key) & (data.region == "overall")]
        if key == "polar":
            record("all_polar_high", z[z.kp > 5])
        z = z[z.eligible]
        for n, q in dict(
            quiet=z.kp <= 3,
            mid=(z.kp > 3) & (z.kp <= 5),
            storm=z.kp > 5,
            slow=z.speed < 400,
            fast=z.speed >= 500,
            south=z.bz < 0,
            north=z.bz >= 0,
            low_ec=z.ec < 3000,
            high_ec=z.ec >= 7000,
        ).items():
            if q.any():
                record(key + "_" + n, z[q])

    def save(z, name):
        z.to_csv(out / (name + ".csv"), index=False, float_format="%.7g")

    save(pd.DataFrame(tables), "summary")
    save(pd.DataFrame(paired_rows), "paired")
    al = stack("alpha")

    def alpha(s):
        return (
            s.groupby(["group", "method", "sector"])
            .agg(
                alpha=("mean", "mean"),
                sd=("mean", "std"),
                difference=("change", "mean"),
                saturation=("bound", "mean"),
                n=("mean", "size"),
            )
            .reset_index()
        )

    extra = al[(al.group == "ssusi") & (al.kp > 3)].copy()
    extra["group"] = "ssusi_active"
    save(alpha(pd.concat([al, extra])), "gains")
    z = stack("draws")
    z = z[z.eligible]
    cols = [str(s) for s in seeds]
    r = z.groupby(["group", "method", "metric", "trainseed"])[cols].mean().reset_index()
    r["mean"] = r[cols].mean(1)
    r["ddpm_sd"] = r[cols].std(1)
    save(r, "seeds")
    print(len(tables), len(paired_rows))


if __name__ == "__main__":
    summarize()
