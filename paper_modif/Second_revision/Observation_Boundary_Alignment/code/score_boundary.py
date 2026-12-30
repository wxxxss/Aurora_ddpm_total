"""Score unchanged targets, observed boundary pairs, and observation fidelity."""

import sys
from functools import lru_cache
from multiprocessing import Pool
import pandas as pd
from boundary_data import (
    cases,
    irregular,
    variants,
    cached,
    work,
    cfg,
    seeds,
    lat,
    mlt,
    b,
    utc,
    ll,
    tt,
    cycle,
    np,
)
from align_boundary import field, fill, transition
from boundary_data import neighbours
from measure_oracle import flux, structure, eligible_profiles, mean
from metrics import center


@lru_cache(None)
def batch(sat, kind):
    fun = irregular if kind == "irregular" else cases
    d = fun(sat)
    return d, variants(sat, d, kind == "irregular")


@lru_cache(100)
def file(sat, kind, label, m, seed):
    p = work / f"{sat}_{kind}_{label}_{m}_{seed}.npy"
    return np.load(p, mmap_mode="r") if p.exists() else None


def outputs(sat, kind, label, seed, i):
    d, m = batch(sat, kind)
    y, v, q, o, c = [d[n][i] for n in ["y", "v", "q", "o", "c"]]
    seen = np.where(v, y, 0)
    mode = {"U": "unconditional", "C": "conditional"}[label]
    base = (
        cached(sat, mode)[seeds.index(seed), i]
        if kind != "irregular"
        else file(sat, kind, label, "M0", seed)[i]
    )
    assert np.array_equal(base[v], y[v])

    def pred(name):
        z = file(sat, kind, label, name, seed)
        if z is not None:
            return z[i]
        for n in m:
            if np.array_equal(m[name], m[n]):
                z = file(sat, kind, label, n, seed)
                if z is not None:
                    return z[i]
        if np.array_equal(m[name], d["v"]):
            return base
        raise FileNotFoundError((sat, kind, label, name, seed))

    overlap = pred("M3")
    retained = m["M3"][i]
    s, p, info = field(seen, overlap, v, retained, c)
    oo, _, dinfo = field(seen, o, v, retained, c)
    if seed == seeds[0] and i in [0, 4]:
        altered = np.where(q, 12345.0, y)
        replay, rp, ri = field(np.where(v, altered, 0), overlap, v, retained, c)
        assert ri == info and p.keys() == rp.keys()
        assert all(np.array_equal(a, d) for a, d in zip(s, replay))
        assert all(np.array_equal(p[n], rp[n]) for n in p)
    assert np.isfinite(overlap).all() and np.array_equal(
        overlap[retained], seen[retained]
    )
    methods = {
        "O": fill(seen, v, o),
        "M0": base,
        "M3": fill(seen, v, overlap),
        "B2": transition(seen, v, base),
    }
    methods.update({f"S{n}": fill(seen, v, x) for n, x in enumerate(s, 1)})
    methods.update({f"O{n}": fill(seen, v, x) for n, x in enumerate(oo[:3], 1)})
    fits = {f"S{n}": info for n in range(1, 5)}
    fits.update({f"O{n}": dinfo for n in range(1, 4)})
    if kind != "irregular":
        methods.update(
            M1raw=pred("M1"),
            M1rest=fill(seen, v, pred("M1")),
            M1uniform=fill(seen, v, pred("M1uniform")),
            M2=fill(seen, v, pred("M2")),
        )
        if seed == seeds[0]:
            for name in ["M3short", "M3long"]:
                methods[name] = fill(seen, v, pred(name))
    for name, z in methods.items():
        assert np.isfinite(z).all() and z.min() >= 0
        if name != "M1raw":
            assert np.array_equal(z[v], y[v])
    return d, methods, retained, overlap, fits, p


def geometry(q, v, c):
    d, nearest = neighbours(v)
    if np.isfinite(c):
        x = cycle(mlt - c + 0.125)
        edge = 4 - abs(x)
        return q & (edge <= 0.5), q & (edge <= 1), q & (abs(x) <= 1), d, nearest
    return q & (d <= 200), q & (d <= 400), q & (d > 600), d, nearest


def profile_series(y, q):
    a = np.where(q, y, 0)
    mass = a.sum(0)
    mu = (lat @ a) / np.maximum(mass, 1e-12)
    width = np.sqrt((a * (ll - mu) ** 2).sum(0) / np.maximum(mass, 1e-12))
    good = (mass >= 1e-5) & (q.sum(0) >= 8)
    rr = q.sum(0)
    low = np.min(np.where(q, ll, np.inf), axis=0)
    high = np.max(np.where(q, ll, -np.inf), axis=0)
    full = good & (rr >= 16) & (abs((high - low) / (lat[1] - lat[0]) + 1 - rr) < 0.1)
    peak = np.max(a, axis=0)
    return (
        np.where(good, mu, np.nan),
        np.where(full, width, np.nan),
        peak,
        lat[a.argmax(0)],
    )


def regular_seams(q, v, c):
    cols0 = np.arange(96)
    x = cycle(mlt - c + 0.125)
    for direction in [-1, 1]:
        pos = direction * x - 4
        obs = cols0[(pos > 0) & (pos <= 1.51)]
        hid = cols0[(pos < 0) & (pos >= -1.01)]
        h = np.array([j for j in hid if q[:, j].sum() >= 8])
        k = np.array([j for j in obs if v[:, j].sum() >= 8])
        if min(len(h), len(k)) < 3:
            continue
        ix = np.r_[h, k]
        m = q | v
        common = m[:, ix].all(1)
        if common.sum() < 8:
            continue
        sub = np.zeros_like(q)
        sub[:, ix] = common[:, None]
        yield h, k, pos, sub


def seam_metrics(y, z, seams):
    out = []
    for h, k, pos, support in seams:
        a, wa, peak, ridge = profile_series(y, support)
        f, wf, pk, pr = profile_series(z, support)
        ids = np.r_[h, k]
        if not np.isfinite(a[ids] + f[ids]).all() or np.min(peak[ids]) < 0.2:
            continue
        yt = np.polyfit(pos[h], a[h], 1)[0]
        zt = np.polyfit(pos[h], f[h], 1)[0]
        s = np.polyfit(pos[k], a[k], 1)[0]
        q0 = np.polyfit(pos[ids], a[ids], 2)[0]
        q1 = np.polyfit(pos[ids], f[ids], 2)[0]
        first = h[np.argmax(pos[h])]
        last = k[np.argmin(pos[k])]
        spacing = pos[last] - pos[first]
        angle = lambda x: np.rad2deg(np.arctan(x / 5))
        out.append(
            dict(
                slope=abs(zt - yt),
                truth_turn=abs(angle(yt) - angle(s)),
                turn=abs((angle(zt) - angle(s)) - (angle(yt) - angle(s))),
                curvature=abs(2 * (q1 - q0)),
                step=abs((f[first] - f[last]) - (a[first] - a[last])) / spacing,
                width_step=abs((wf[first] - wf[last]) - (wa[first] - wa[last])),
                ridge_slope=abs(np.polyfit(pos[h], pr[h] - ridge[h], 1)[0]),
                ridge=mean(abs(pr[h] - ridge[h])),
                gaps=float(spacing),
            )
        )
    return {
        k: mean([x[k] for x in out if np.isfinite(x[k])])
        for k in (out[0] if out else [])
    }


def edge_pairs(q, v, diagonal=False):
    ans = []
    for p, r in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        vp = np.roll(v, (-p, -r), (0, 1))
        if p:
            vp[-1 if p > 0 else 0] = False
        i, j = np.where(q & vp)
        ans.extend(zip(i, j, i + p, (j + r) % 96))
    return np.array(ans, dtype=int).reshape(-1, 4).T


def gradient(y, z, pairs, nearest, q):
    if not pairs.shape[1]:
        # The guard forms a real gap: use the nearest retained point and report separation.
        i, j = np.where(q)
        if not len(i):
            return {}
        p, r = np.unravel_index(nearest[i, j], q.shape)
        diag = 1
    else:
        i, j, p, r = pairs
        diag = 0
    dx = np.hypot(
        lat[i] - lat[p],
        15 * cycle(mlt[j] - mlt[r]) * np.cos(np.deg2rad((lat[i] + lat[p]) / 2)),
    )
    yp = y[i, j] - y[p, r]
    diff = z[i, j] - z[p, r]
    assert np.min(dx) > 0
    return dict(
        jump=mean(abs(diff)),
        truth_jump=mean(abs(yp)),
        gradient=mean(abs(diff - yp) / dx),
        gradient_abs=mean(abs(diff) / dx),
        grad_sup=len(dx),
        grad_distance=mean(dx),
        guard_proxy=diag,
    )


def record(y, v, q, o, c, z, m, release, info):
    n = release.sum()
    w = np.cos(np.deg2rad(ll))
    rr = dict(
        retained=v.sum(),
        released=n,
        release_fraction=n / v.sum(),
        kept_fraction=1 - n / v.sum(),
        original_zero=mean(y[v] == 0),
        original_weak=mean((y[v] > 0) & (y[v] < 1)),
        released_zero=(release & (y == 0)).sum() / v.sum(),
        released_weak=(release & (y > 0) & (y < 1)).sum() / v.sum(),
        false1=mean(z[release] >= 1),
        false5=mean(z[release] >= 5),
        obs_delta=mean(abs(z[v] - y[v])),
        release_mae=mean(abs(z[release] - y[release])),
        release_bias=mean(z[release] - y[release]),
        modified=(z[v] != y[v]).sum() / v.sum(),
        obs_flux_delta=((z[v] - y[v]) * w[v]).sum(),
        obs_area_added=((z[v] >= 1) & (y[v] < 1)).sum() / v.sum(),
        missing_flux=mean(z[~v]),
        missing_area=mean(z[~v] >= 1),
        **info,
    )
    return rr


def one(job):
    sat, kind, label, seed, i = job
    d, pred, retained, overlap, info, params = outputs(*job)
    y, v, q, o, c, t = [d[n][i] for n in ["y", "v", "q", "o", "c", "t"]]
    y = y.astype(float)
    q = q & b[:, None]
    meta = dict(
        sat=sat,
        kind="natural" if kind == "main" and i < 4 else kind,
        model=label,
        seed=seed,
        case=i,
        date=str(utc(t).date()),
    )
    bandkey = batch(sat, kind)[1]
    rules = {"M1raw": "M1", "M1rest": "M1"}
    near, edge, core, dd, ix = geometry(q, v, c)
    p = edge_pairs(q, v)
    seams = list(regular_seams(q, v, c)) if np.isfinite(c) else []
    rows = []
    if q.any():
        flds = np.stack(
            [z for name, z in pred.items() if name not in ("M3short", "M3long")]
        )
        valid = eligible_profiles(y, q, flds)
        yy = profile_series(y, q)
        target = np.isfinite(yy[0])
    else:
        natural = (~v) & b[:, None]
        dn, _ = neighbours(v)
        pp = edge_pairs(natural, v)
    for m, z0 in pred.items():
        z = z0.astype(float)
        key = (
            rules.get(m, m)
            if m in ["M1raw", "M1rest", "M1uniform", "M2", "M3short", "M3long"]
            else (
                "M3"
                if m.startswith("S") or m.startswith("O") and m != "O" or m == "M3"
                else ""
            )
        )
        rv = v & ~bandkey[key][i] if key else np.zeros_like(v)
        r = record(y, v, q, o, c, z, m, rv, info.get(m, {}))
        if m == "M3":
            r.update(overlap_rmse=np.sqrt(mean((overlap[rv] - y[rv]) ** 2)))
        if q.any():
            r.update(flux(y, z, q, True))
            sv = (
                structure(y, z, q, c, valid, match=False)
                if np.isfinite(c)
                else structure(y, z, q, 0, valid, match=False)
            )
            if not np.isfinite(c):
                for h in [
                    "center",
                    "trend",
                    "cr",
                    "trend_mid",
                    "trend_edge",
                    "center_bias",
                    "bins",
                    "links",
                ]:
                    sv.pop(h, None)
            r.update(sv)
            zz = profile_series(z, q)
            for n, h in [("centre05", near), ("centre1", edge), ("core", core)]:
                yc = profile_series(y, h)[0]
                zc = profile_series(z, h)[0]
                r[n] = mean(abs(yc - zc)[np.isfinite(yc + zc)])
            widths = valid & edge.any(0) & np.isfinite(yy[1] + zz[1])
            ratios = widths & (yy[1] > 1e-8)
            r.update(
                width=mean(abs(yy[1][widths] - zz[1][widths])),
                truth_width=mean(yy[1][widths]),
                pred_width=mean(zz[1][widths]),
                width_ratio=mean(zz[1][ratios] / yy[1][ratios]),
                strong_area=mean(z[q] >= 1),
                truth_area=mean(y[q] >= 1),
                zero_false1=mean(z[q & (y == 0)] >= 1),
                weak_mae=mean(abs(z[q & (y < 1)] - y[q & (y < 1)])),
                integral_bias=(np.cos(np.deg2rad(ll[q])) * (z[q] - y[q])).sum(),
            )
            r.update(gradient(y, z, p, ix, near))
            r.update(seam_metrics(y, z, seams))
            if np.isfinite(c):
                a, _ = center(y, q, c)
                f, _ = center(z, q, c)
                e = (f - a)[np.isfinite(a + f)]
                r["anomaly"] = np.std(e) if len(e) >= 2 else np.nan
            for thr in [0.2] + cfg["alignment"]["ridge_sensitivity"]:
                edgecols = edge.any(0) & target
                r["break_" + str(thr)] = mean(zz[2][edgecols & (yy[2] >= thr)] < thr)
                r["false_" + str(thr)] = mean(zz[2][edgecols & (yy[2] < thr)] >= thr)
        else:
            if pp.shape[1]:
                aa, jj, rr, cc = pp
                r["jump"] = mean(abs(z[aa, jj] - y[rr, cc]))
                r["jump_display"] = mean(abs(z[aa, jj] - z[rr, cc]))
            # Compare strong retained profiles with nearby generated-side profiles.
            ay, aw, ap, _ = profile_series(y, v & b[:, None])
            f, fw, fp, _ = profile_series(z, (~v) & b[:, None])
            pairs = []
            for j in np.flatnonzero(np.isfinite(ay) & (ap >= 0.2)):
                ds = abs(cycle(mlt - mlt[j]))
                k = np.argmin(
                    np.where(np.isfinite(f) & (fp >= 0.2) & (ds > 0), ds, np.inf)
                )
                if ds[k] <= 0.5 and np.isfinite(f[k]) and fp[k] >= 0.2 and ds[k] > 0:
                    pairs.append((j, k))
            if pairs:
                j, k = np.array(pairs).T
                r.update(
                    natural_center_jump=mean(abs(ay[j] - f[k])),
                    natural_width_jump=np.nanmean(abs(aw[j] - fw[k])),
                )
        rows.append(dict(**meta, method=m, **r))
    if (
        seed == 8711
        and params
        and (
            kind == "irregular"
            or i in (1, 2)
            or i == cfg["illustration_rows"]["controlled"][sat]
        )
    ):
        np.savez(work / f"align_{sat}_{kind}_{label}_{i}.npz", **params)
    return rows


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "all"
    for k in ["main", "irregular"] if kind == "all" else [kind]:
        jobs = [
            (s, k, m, r, i)
            for s in ["polar", "ssusi"]
            for m in ["U", "C"]
            for r in seeds
            for i in (
                np.r_[1:3, 4:34] if k == "main" else range(len(irregular(s)["y"]))
            )
        ]
        with Pool(8) as pool:
            rows = []
            for n, part in enumerate(pool.imap(one, jobs)):
                rows.extend(part)
                if n % 100 == 0:
                    print(k, n, len(rows), flush=True)
        pd.DataFrame(rows).to_pickle(work / f"{k}_metrics.pkl")
