"""Oracle diagnostic using held-out truth. Not an operational prediction.
Prepare a small public table from broad cohorts only. No rows identifying events,
small strata, individual predictions, extrema or gains. Run after tables.py.
"""

from inputs import *


def public():
    raw = pd.read_pickle(tmp / "cases.pkl")
    selected = []
    for group in list(cfg["cohorts"]) + ["ssusi_common", "polar_common"]:
        a = raw[raw.group == group.split("_")[0]]
        if group.endswith("_common"):
            a = a[a.ok]
        else:
            a = a[a.model.isin(["A", "H", "O"])]
        for (scope, m, stage), g in a.groupby(["scope", "model", "stage"]):
            if scope not in ["full", "safe", "same", "cv", "high5", "high10", "night"]:
                continue
            if scope == "night" and group != "night05":
                continue
            if group.endswith("_common") and scope != "full":
                continue
            if g.date.nunique() < 10:
                continue
            row = dict(
                notice=notice,
                cohort=group,
                region=scope,
                source=m,
                fit=stage,
                n=len(g),
                dates=g.date.nunique(),
            )
            for col in [
                "mae",
                "rmse",
                "bias",
                "pred",
                "peakerr",
                "mae5",
                "bias5",
                "pred10",
                "weak_mae",
                "false5",
                "cos",
                "w1",
                "center",
                "peak_lat",
                "width_mae",
                "dice5",
                "relative_sse",
            ]:
                if g.dropna(subset=[col]).date.nunique() >= 10:
                    row[col] = g[col].mean()
            selected.append(row)
    z = pd.DataFrame(selected)
    assert z.dates.min() >= 10
    z.to_csv(out / "cohort_means.csv", index=False, float_format="%.6g")
    # Publish primary 30-case cohorts only, no small strata or leave-one-out extremes.
    pairs = pd.read_csv(out / "paired.csv")
    keep = (
        pairs.group.isin(["polar", "ssusi"])
        & (pairs.n == 30)
        & (pairs.dates >= 10)
        & pairs.scope.isin(["full", "safe"])
    )
    fields = [
        "notice",
        "group",
        "scope",
        "pair",
        "metric",
        "n",
        "dates",
        "delta",
        "lo",
        "hi",
        "improve",
        "wins",
    ]
    primary = pairs.loc[keep, fields]
    assert len(primary) and primary.n.min() == 30
    primary.to_csv(out / "primary_comparisons.csv", index=False, float_format="%.5g")
    print("Primary comparisons", len(primary))
    print(len(z), z.dates.min(), z.columns.tolist())


if __name__ == "__main__":
    public()
