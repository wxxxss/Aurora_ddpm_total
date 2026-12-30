"""Verify archived support, seed order and historical geometry before propagation."""

import os
from pathlib import Path
from multiprocessing import Pool
from sources2d import (
    np,
    pd,
    config,
    cache,
    read,
    fields,
    get,
    transition,
    utc,
    seeds,
    legacy,
    methods,
)
from apply2d import tasks, path
from contacts import contacts, summarize

root = Path(__file__).resolve().parents[1]
out = Path(os.environ["AR"])
cfg = read(root / "configs/protocol.json")
models = [
    "O",
    "M0",
    "B2",
    "D3",
    "R1",
    "R2",
    "R3",
    "R2-rotated",
    "O-B2",
    "O-R1",
    "O-R2",
    "O-R3",
]


def load(job):
    return pd.read_pickle(path(*job))


def previous(job):
    return pd.read_pickle(cache / ("contacts_" + path(*job).name))


def result(job):
    return out / path(*job).name


def check(job):
    sat, k, i = job
    y, v, q, c, t, pred, _ = load(job)
    truth, seen, hidden, o, centre, stamp = get(*job)
    assert (
        np.array_equal(y, truth, equal_nan=True)
        and np.array_equal(v, seen)
        and np.array_equal(q, hidden)
    )
    assert t == stamp and np.isclose(c, centre, equal_nan=True)
    labels, arcs = previous(job)
    assert labels == [(m, j, h) for m in "CU" for j in range(5) for h in methods]
    for m, j in pred:
        a = pred[m, j]
        assert np.array_equal(a["M0"], fields(sat, k, m)[j, i])
        assert np.array_equal(a["O"], np.where(v, y, o))
        assert np.array_equal(a["B2"], transition(np.where(v, y, 0), v, a["M0"]))
    if not q.any():
        return []
    fresh = contacts(y, v, q, [pred[m, j][h] for m, j, h in labels])
    assert len(fresh) == len(arcs)
    for a, r in zip(fresh, arcs):
        assert all(
            a.get(key) == r.get(key)
            for key in ["anchor", "common", "true", "measurable"]
        )
    score = legacy(y, v, q, c)
    records = []
    for n, (m, j, h) in enumerate(labels, 1):
        if h in ["M0", "B2", "O", "D3"]:
            records.append(
                dict(
                    sat=sat,
                    kind=k,
                    case=i,
                    model=m,
                    seed=seeds[j],
                    method=h,
                    **summarize(fresh, n),
                    **score(pred[m, j][h])
                )
            )
    return records


if __name__ == "__main__":
    import warnings

    warnings.simplefilter("ignore", RuntimeWarning)
    jobs = tasks()
    assert len(jobs) == 126 and list(seeds) == list(range(8711, 8716))
    for s, k, i in jobs:
        if k == "natural":
            print(s, i, utc(get(s, k, i)[-1]))
        for m in "CU":
            fields(s, k, m)
    with Pool(6) as p:
        a = pd.DataFrame([x for rows in p.map(check, jobs) for x in rows])
    keys = ["sat", "kind", "case", "model", "seed", "method"]
    z = a.set_index(keys)
    ref = pd.read_pickle(cache / "scores.pkl").set_index(keys).loc[z.index]
    for h in ["position", "direction", "spread", "ratio", "recovery", "rmse", "core"]:
        assert np.allclose(z[h], ref[h], equal_nan=True, atol=1e-10), h
    print(len(a), "verified")
    print(
        a[(a.model == a.sat.map(config["primary"])) & (a.kind == "main")]
        .groupby(["sat", "method"])[
            ["position", "direction", "spread", "recovery", "rmse", "core"]
        ]
        .mean()
        .round(5)
        .to_string()
    )
