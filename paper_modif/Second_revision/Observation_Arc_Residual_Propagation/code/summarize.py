"""Equal-case paired comparisons using the existing date cluster resampling scheme."""

from archive import np, pd, cfg, out, root, models, config
from stats2d import compare, weights, key
from multiprocessing import Pool

pairs = [(h, "M0") for h in models if h != "M0"] + [
    ("M0", "O"),
    ("B2", "O-B2"),
    ("R2", "R1"),
    ("R2", "R2-rotated"),
    ("R3", "R2"),
    ("R3", "R1"),
    ("R3", "D3"),
]
for h in ["R1", "R2", "R3"]:
    pairs.extend([(h, "B2"), (h, "O-" + h), ("O-" + h, "O")])
primary = cfg["primary_metrics"]
higher = ["recovery", "local_dice"] + [
    h + str(i) for h in ["recall", "precision", "dice"] for i in [1, 5, 10]
]
extra = [
    "center",
    "w1",
    "anomaly",
    "trend",
    "core_trend",
    "gradient",
    "jump",
    "energy",
    "false10",
    "false_zero",
    "zero_bias",
    "weak_error",
    "bright1",
    "bright5",
    "bright10",
    "peak5",
    "profile_tv",
    "local_energy",
    "concentration",
    "lost_rate",
    "wrong_angle_rate",
    "false_rate",
    "joint_position",
    "joint_direction",
    "joint_spread",
    "joint_ratio",
    "width_deviation",
] + higher[1:]
distance = [
    h + str(i)
    for i in range(5)
    for h in [
        "distance",
        "peak",
        "position",
        "direction",
        "spread",
        "profile",
        "false5d",
        "integral_error",
    ]
]


def group(item):
    (s, k, m), d = item
    d = d.sort_values(["method", "case", "seed"])
    dates = d[d.method == "M0"].date.values[::5]
    n = len(dates)
    metrics = [h for h in primary + extra + distance if h in d]
    values = {h: f[metrics].values.reshape(n, 5, -1) for h, f in d.groupby("method")}
    rows = []
    for h, ref in pairs:
        masks = {"all": np.ones(n, bool)}
        if h in ["R1", "R2", "R3"] and ref == "M0":
            a = d[d.method == h]
            effect = a.groupby("case").effect.max().values > 0
            masks.update(engaged=effect, inactive=~effect)
            if h != "R1":
                changed = a.groupby("case").distinctQ.max().values > 0
                masks.update(increment=changed, fallback=~changed)
        for subset, mask in masks.items():
            if not mask.any():
                continue
            for j, name in enumerate(metrics):
                if subset != "all" and name not in primary:
                    continue
                if name in distance and (
                    ref != "M0" or h not in ["B2", "R1", "R2", "R3"]
                ):
                    continue
                x = compare(
                    values[h][mask, :, j],
                    values[ref][mask, :, j],
                    dates[mask],
                    "recovery" if name in higher else name,
                )
                if not x:
                    continue
                x["metric"] = name
                if name in ("ratio", "joint_ratio"):
                    for col in ["pct", "pct_lo", "pct_hi"]:
                        x[col] = np.nan
                rows.append(
                    dict(sat=s, kind=k, model=m, method=h, ref=ref, subset=subset, **x)
                )
    weights.cache_clear()
    return rows


if __name__ == "__main__":
    df = pd.read_pickle(out / "scores.pkl")
    df["width_deviation"] = abs(df.ratio - 1)
    assert df.groupby(key).size().eq(5).all()
    df.groupby(key).mean(numeric_only=True).to_pickle(out / "means.pkl")
    with Pool(5, maxtasksperchild=1) as pool:
        records = [
            r
            for batch in pool.imap_unordered(
                group, df[df.kind != "natural"].groupby(key[:3])
            )
            for r in batch
        ]
    a = pd.DataFrame(records)
    a.to_pickle(out / "paired.pkl")
    main = (
        (a.model == a.sat.map(config["primary"]))
        & a.kind.isin(["main", "irregular"])
        & (a.subset == "all")
        & (a.dates >= 10)
    )
    use = (
        (a.ref.eq("M0") & a.method.isin(["O", "B2", "R1", "R2", "R3", "O-R3"]))
        | ((a.method == "R3") & a.ref.isin(["B2", "O-R3", "R2"]))
        | ((a.method == "R2") & a.ref.isin(["R1", "R2-rotated"]))
        | ((a.method == "R1") & a.ref.eq("O-R1"))
        | ((a.method == "B2") & a.ref.eq("O-B2"))
    )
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
        "wins",
        "n",
        "dates",
        "seeds_plus",
    ]
    public = a[main & use & a.metric.isin(primary + ["w1"])][cols].sort_values(cols[:6])
    public.to_csv(
        root / "results/main_aggregates.csv", index=False, float_format="%.8g"
    )
    print(len(records), len(public), public.dates.min())
