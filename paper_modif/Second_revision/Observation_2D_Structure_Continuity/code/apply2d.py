"""Run bounded geometry once per archived prediction. Preserve unmodified inputs separately."""

from multiprocessing import Pool
import pickle
from sources2d import (
    cache,
    years,
    groups,
    indices,
    get,
    fields,
    np,
    pd,
    transition,
    seeds,
    utc,
)
from ridges import correct, area


def tasks():
    return [
        (s, k, i)
        for s in years
        for k in (groups if s == "ssusi" else groups[:3])
        for i in indices(s, k)
    ]


def path(s, k, i):
    return cache / f"{s}_{k}_{i}.pkl"


def apply(job):
    s, k, i = job
    y, v, q, o, c, t = get(*job)
    seen = np.where(v, y, 0.0)
    masked = np.where(v, np.where(q, 99999.0, y), 0.0)
    pred = {}
    params = {}
    diag = []

    def adjust(m, j, z):
        corrected, checks, info, records = correct(z, seen, v)
        if j == 0 and q.any():
            test = correct(z, masked, v)
            assert all(np.array_equal(x, a) for x, a in zip(test[0], corrected))
            assert pickle.dumps(test[1:]) == pickle.dumps((checks, info, records))
        params[m, j] = records
        for h, (out, d) in enumerate(zip(corrected, checks), 1):
            if m == "O" and h < 3:
                continue
            name = "O-D3" if m == "O" else "D" + str(h)
            changed = out != z
            d.update(
                sat=s,
                kind=k,
                case=i,
                date=str(utc(t).date()),
                model=m,
                seed=seeds[j],
                method=name,
                q_changed=(changed & q).sum() / max(1, q.sum()),
                q_effect=int((changed & q).any()),
                flux_change=(area * (out - z)).sum()
                / max((area[~v] * z[~v]).sum(), 1e-9),
                local_change=(area * (out - z)).sum()
                / max((area[changed] * z[changed]).sum(), 1e-9),
                **info,
            )
            diag.append(d)
        return corrected

    oo = np.where(v, y, o)
    od = adjust("O", 0, oo)[2]
    for m in "CU":
        for j, z in enumerate(fields(s, k, m)[:, i]):
            assert np.array_equal(z[v], seen[v])
            a, b, d = adjust(m, j, z)
            pred[m, j] = {
                "M0": z,
                "B2": transition(seen, v, z),
                "D1": a,
                "D2": b,
                "D3": d,
                "O": oo,
                "O-D3": od,
            }
            for x in pred[m, j].values():
                assert (
                    np.array_equal(x[v], seen[v])
                    and np.isfinite(x).all()
                    and x.min() >= 0
                )
    pd.to_pickle((y, v, q, c, t, pred, params), path(*job))
    return diag


if __name__ == "__main__":
    jobs = tasks()
    for s, k, i in jobs:
        for m in "CU":
            fields(s, k, m)
    with Pool(8) as p:
        rows = [r for group in p.imap_unordered(apply, jobs) for r in group]
    df = pd.DataFrame(rows)
    df.to_pickle(cache / "diagnostics.pkl")
    print(
        len(jobs),
        len(df),
        df[["max_move", "jmin", "jmax", "modified"]].agg(["min", "max"]),
    )
    print(
        df.query("kind=='natural' and seed==8711 and method=='D3'").to_string(
            index=False
        )
    )
