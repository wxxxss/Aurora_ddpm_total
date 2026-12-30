"""Score frozen contacts and whole fields, never send hidden flux to propagation."""

from multiprocessing import Pool
import warnings
from archive import (
    np,
    pd,
    models,
    tasks,
    load,
    previous,
    result,
    cfg,
    out,
    seeds,
    utc,
    cache,
)
from boundary_data import neighbours
from sources2d import b, legacy, geometry, eligible_profiles, edge_pairs
from evaluate2d import whole
from contacts import moments, contacts, summarize
from ridges import xy, area

A = area.ravel()


def methods(base, data, m, j):
    p = base[m, j]
    return {
        h: (
            p[h]
            if h in p
            else data["O", 0][h[2:]] if h.startswith("O-") else data[m, j][h]
        )
        for h in models
    }


def profiles(fields, ids, x):
    # Fixed physical samples, with a common area-weighted footprint.
    group = np.rint(x / 100).astype(int)
    bins = np.unique(group)
    w = (bins[:, None] == group) * A[ids]
    prof = (fields[:, ids] @ w.T) / w.sum(1)
    return bins * 100, prof


def band_metrics(vals, ids, x):
    _, p = profiles(vals, ids, x)
    peak = p.max(1)
    mass = vals[:, ids] * A[ids]
    total = mass.sum(1)
    concentration = mass[:, abs(x) <= 150].sum(1) / np.maximum(total, 1e-10)
    shape = p / np.maximum(p.sum(1, keepdims=True), 1e-10)
    r = dict(
        peak=abs(peak - peak[0]),
        peak_bias=peak - peak[0],
        relative_peak=(peak - peak[0]) / max(1, peak[0]),
        peak_est=peak,
        profile=np.sqrt(np.mean((p - p[0]) ** 2, axis=1)),
        profile_tv=abs(shape - shape[0]).sum(1) / 2,
        local_energy=abs(total - total[0]),
        concentration=abs(concentration - concentration[0]),
    )
    strong = vals[:, ids] >= max(0.2, 0.5 * vals[0, ids].max())
    r["local_dice"] = (
        2 * (strong & strong[0]).sum(1) / np.maximum(1, strong.sum(1) + strong[0].sum())
    )
    if peak[0] >= 5:
        r["peak5"] = r["peak"]
    return r


def score_contacts(y, v, q, dist, values, old):
    rows = contacts(y, v, q, values)
    assert len(rows) == len(old)
    vals = np.stack(([y] if q.any() else [values[0]]) + values).reshape(
        len(values) + 1, -1
    )
    metrics = {}

    def add(h, x):
        metrics.setdefault(h, []).append(x)

    for a, orig in zip(rows, old):
        assert a["anchor"] == orig["anchor"]
        origin = xy[a["anchor"]]
        r = xy - origin
        radius = np.linalg.norm(r, axis=1)
        if not q.any():
            if "observed_sd" not in a or a["observed_sd"] < 12:
                continue
            ids = np.flatnonzero((~v & b[:, None]).ravel() & (radius <= 630))
            mu, t, n, w, valid, _, _ = moments(vals, ids, r[ids])
            add("natural_ratio", np.where(valid, w / a["observed_sd"], np.nan))
            add("local_max", vals[:, ids].max(1))
            continue
        if not a["true"]:
            continue
        if a["measurable"]:
            # Historical and new shared samples are computed independently.
            if a["common"] and orig["common"]:
                for h in ["position", "direction", "spread", "ratio"]:
                    add("joint_" + h, a[h])
            a["common"] = orig["common"]
            ids = np.flatnonzero(q.ravel() & (radius <= 630))
            x = r[ids] @ orig["normal"] - orig["transverse"][0]
            for h, value in band_metrics(vals, ids, x).items():
                add(h, value)
            # Distance sensitivity, with a local frame inferred only from truth in each bin.
            tube = (
                q.ravel()
                & (radius <= 1650)
                & (abs(r @ orig["normal"] - orig["transverse"][0]) <= 520)
            )
            for l, (lo, hi) in enumerate(zip(cfg["bins"], cfg["bins"][1:])):
                ii = np.flatnonzero(tube & (dist.ravel() > lo) & (dist.ravel() <= hi))
                if len(ii) < 5 or vals[0, ii].max() < 0.2:
                    continue
                m, t, n, w, valid, _, weight = moments(vals, ii, r[ii])
                if not valid[0] or w[0] < 12:
                    continue
                normal = n[0]
                pos = m @ normal
                width = np.sqrt(np.maximum(0, weight @ (r[ii] @ normal) ** 2 - pos**2))
                energy = band_metrics(vals, ii, r[ii] @ normal - pos[0])
                for h in ["profile", "peak", "local_energy"]:
                    add(h + str(l), energy[h])
                add("position" + str(l), abs(pos - pos[0]))
                add("spread" + str(l), abs(width - width[0]))
                add(
                    "direction" + str(l),
                    np.where(
                        valid, np.rad2deg(np.arccos(np.clip(abs(t @ t[0]), 0, 1))), 90
                    ),
                )
    avg = {h: np.nanmean(a, axis=0) for h, a in metrics.items()}
    outrows = []
    for j in range(1, len(vals)):
        r = summarize(rows, j)
        r.update({h: x[j] for h, x in avg.items()})
        for h, n in [
            ("lost", "crossings"),
            ("wrong_angle", "crossings"),
            ("false", "dark"),
        ]:
            r[h + "_rate"] = r[h] / r[n] if r[n] else np.nan
        r["joint_n"] = len(metrics.get("joint_position", []))
        outrows.append(r)
    return outrows


def pixel(y, z, q, dist):
    u = y[q]
    f = z[q]
    r = {}
    for a in [1, 5, 10]:
        p = u >= a
        pred = f >= a
        tp = (p & pred).sum()
        r["recall" + str(a)] = tp / p.sum() if p.any() else np.nan
        r["precision" + str(a)] = tp / pred.sum() if pred.any() else np.nan
        r["dice" + str(a)] = 2 * tp / (p.sum() + pred.sum()) if p.any() else np.nan
        r["bright" + str(a)] = np.sqrt(np.mean((f[p] - u[p]) ** 2))
    r.update(
        false5=np.mean(f[u < 1] >= 5),
        false10=np.mean(f[u < 5] >= 10),
        false_zero=np.mean(f[u == 0] >= 1),
        zero_bias=np.mean(f[u == 0]),
        weak_error=np.mean(abs(f[u < 1] - u[u < 1])),
    )
    for l, (lo, hi) in enumerate(zip(cfg["bins"], cfg["bins"][1:])):
        mask = q & (dist > lo) & (dist <= hi)
        if mask.any():
            r["distance" + str(l)] = np.sqrt(((z[mask] - y[mask]) ** 2).mean())
            r["false5d" + str(l)] = np.mean(z[mask & (y < 1)] >= 5)
            r["integral_error" + str(l)] = abs(area[mask] @ (z[mask] - y[mask]))
    return r


def diagnostics(z, base, other, v, q, y, d):
    delta = abs(z - base)
    impact = delta >= cfg["impact"]
    near = ~v & (d <= 300)
    mask = q if q.any() else ~v
    return dict(
        changed=np.mean(delta[~v] > 0),
        affected=impact[~v].mean(),
        modifiedQ=(delta[q] > 0).mean(),
        effectQ=impact[q].mean(),
        near=impact[near].mean(),
        nearQ=impact[near & q].mean(),
        strong=impact[q & (y >= 5)].mean(),
        mean_change=delta[~v].mean(),
        max_change=delta.max(),
        extent=d[impact].max() if impact.any() else 0,
        effect=int(impact[mask].any()),
        any_effect=int(impact.any()),
        different=int((abs(z - other) >= cfg["impact"]).any()),
        distinctQ=int((abs(z[mask] - other[mask]) >= cfg["impact"]).any()),
        integral_change=area[~v] @ (z[~v] - base[~v]) / max(1, area[~v] @ base[~v]),
        q_integral_change=area[q] @ (z[q] - base[q]) / max(1, area[q] @ base[q]),
    )


def evaluate(job):
    s, k, i = job
    y, v, q, c, t, base, _ = load(job)
    data, details, info = pd.read_pickle(result(job))
    _, old = previous(job)
    dist = neighbours(v)[0]
    records = []
    diag = []
    samples = {(m, j): methods(base, data, m, j) for m, j in base}
    keys = [(m, j, h) for m, j in base for h in models]
    values = [samples[m, j][h] for m, j, h in keys]
    arcs = score_contacts(y, v, q, dist, values, old)
    if q.any():
        valid = eligible_profiles(y, q, np.stack(values))
        score = legacy(y, v, q, c)
        core = geometry(q, v, c)[2]
    else:
        aa, jj, rr, cc = edge_pairs(~v & b[:, None], v)
    meta = dict(sat=s, kind=k, case=i, date=str(utc(t).date()))
    for (m, j, h), z, local in zip(keys, values, arcs):
        f = samples[m, j]
        bg = f["O" if h.startswith("O") else "M0"]
        other = f[
            {
                "R2": "R1",
                "R3": "R2",
                "R2-rotated": "R1",
                "O-R2": "O-R1",
                "O-R3": "O-R2",
            }.get(h, h)
        ]
        assert np.array_equal(z[v], y[v]) and np.isfinite(z).all() and z.min() >= 0
        r = dict(
            **meta,
            model=m,
            seed=seeds[j],
            method=h,
            **local,
            **diagnostics(z, bg, other, v, q, y, dist)
        )
        if q.any():
            r.update(score(z))
            r.update(whole(y, z.astype(float), q, c, valid, core))
            r.update(pixel(y, z, q, dist))
        else:
            r.update(jump=np.mean(abs(z[aa, jj] - y[rr, cc])))
        records.append(r)
    for (m, j), d in details.items():
        if not d:
            continue
        values = y.ravel()[info["points"]]
        r = d["residual"]
        diag.append(
            dict(
                **meta,
                model=m,
                seed=seeds[j],
                candidates=info["candidates"],
                anchors=len(r),
                directed=(info["confidence"] > 0).sum(),
                width=info["resolved"].sum(),
                positive=(r > 0).sum(),
                negative=(r < 0).sum(),
                clipped=(r != d["raw"]).sum(),
                mean_dist=np.mean(info["distances"]),
                abs_res=np.mean(abs(r)),
                weak=r[values < 1].mean(),
                bright=r[values >= 5].mean(),
                iso=info["iso_mass"],
                forward=info["forward_mass"],
                rotated=info["rotated_mass"]
            )
        )
    return records, diag


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    with Pool(7) as pool:
        result_sets = list(pool.imap_unordered(evaluate, tasks()))
    scores = pd.DataFrame([x for rows, _ in result_sets for x in rows])
    pd.DataFrame([x for _, diag in result_sets for x in diag]).to_pickle(
        out / "diagnostics.pkl"
    )
    keys = ["sat", "kind", "case", "model", "seed", "method"]
    old = pd.read_pickle(cache / "scores.pkl")
    fixed = old[
        (old.kind != "natural") & old.method.isin(["M0", "D3", "B2", "O"])
    ].set_index(keys)
    new = scores.set_index(keys).loc[fixed.index]
    for h in ["position", "direction", "spread", "ratio", "recovery", "rmse", "core"]:
        assert np.allclose(new[h], fixed[h], equal_nan=True, atol=1e-8), h
    scores.to_pickle(out / "scores.pkl")
    print(scores.shape, "verified")
