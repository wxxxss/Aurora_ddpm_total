"""Audit contact recovery and unmodified historical targets after the prediction pass."""

import warnings
from multiprocessing import Pool
from sources2d import (
    np,
    pd,
    cache,
    utc,
    legacy,
    geometry,
    profile_series,
    seeds,
    methods,
    eligible_profiles,
    b,
    edge_pairs,
    work,
)
from apply2d import tasks, path
from contacts import contacts, summarize
from measure_oracle import structure
from metrics import center
from ridges import area


def whole(y, z, q, c, valid, core):
    r = structure(y, z, q, c, valid, True)
    if np.isfinite(c):
        error = center(z, q, c)[0] - center(y, q, c)[0]
        delta = np.diff(error)
    else:
        error = profile_series(z, q)[0] - profile_series(y, q)[0]
        delta = error - np.roll(error, 1)
    e = profile_series(z, core)[0] - profile_series(y, core)[0]
    r.update(
        center=np.nanmean(abs(error)),
        anomaly=np.nanstd(error) if np.isfinite(error).sum() > 1 else np.nan,
        trend=np.nanmean(abs(delta)),
        core_trend=np.nanmean(abs(e - np.roll(e, 1))),
        energy=abs(area[q] @ (z[q] - y[q])),
        integral=area[q] @ z[q],
    )
    return r


def evaluate(job):
    s, k, i = job
    y, v, q, c, t, pred, _ = pd.read_pickle(path(*job))
    labels = [(m, j, h) for m, j in pred for h in methods]
    values = [pred[m, j][h] for m, j, h in labels]
    arcs = contacts(y, v, q, values)
    pd.to_pickle((labels, arcs), cache / ("contacts_" + path(*job).name))
    if q.any():
        valid = eligible_profiles(y, q, np.stack(values))
        score = legacy(y, v, q, c)
        core = geometry(q, v, c)[2]
    else:
        aa, jj, rr, cc = edge_pairs(~v & b[:, None], v)
    records = []
    for j, ((m, l, h), z) in enumerate(zip(labels, values), 1):
        r = dict(
            sat=s,
            kind=k,
            case=i,
            model=m,
            seed=seeds[l],
            date=str(utc(t).date()),
            method=h,
            observed_max=abs(y[v] - z[v]).max(),
            **summarize(arcs, j)
        )
        if q.any():
            r.update(score(z))
            r.update(whole(y, z.astype(float), q, c, valid, core))
        else:
            r.update(jump=np.mean(abs(z[aa, jj] - y[rr, cc])))
        records.append(r)
    return records


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    with Pool(8) as p:
        df = pd.DataFrame(
            [r for records in p.imap_unordered(evaluate, tasks()) for r in records]
        )
    assert df.observed_max.max() == 0
    df.to_pickle(cache / "scores.pkl")
    keys = ["sat", "kind", "case", "method", "model"]
    base = pd.read_pickle(cache / "baseline.pkl")
    scores = df.groupby(keys).mean(numeric_only=True).loc[base.index]
    ref = pd.read_pickle(work / "cases.pkl").set_index(keys).loc[base.index]
    for h in ["centre05", "width", "slope", "gradient", "rmse", "core"]:
        print(h, np.nanmax(abs(scores[h] - ref[h])))
        assert np.allclose(scores[h], ref[h], atol=1.0e-6, equal_nan=True)
    print(
        df.query("seed==8711 and model=='C' and method=='M0'")
        .groupby(["sat", "kind"])[["crossings", "usable", "common", "unmeasurable"]]
        .sum()
    )
