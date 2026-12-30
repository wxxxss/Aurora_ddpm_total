"""Load and verify the archived fields before applying any coordinate change."""

from pathlib import Path
from functools import lru_cache
import os
import pandas as pd
import numpy as np
from boundary_data import (
    C,
    A,
    work,
    cases,
    irregular,
    cached,
    locked,
    utc,
    read,
    seeds,
    b,
    lat,
    mlt,
    years,
    digest,
)
from align_boundary import transition
from score_boundary import (
    geometry,
    gradient,
    edge_pairs,
    regular_seams,
    seam_metrics,
    profile_series,
)
from measure_oracle import eligible_profiles

root = Path(__file__).resolve().parents[1]
cache = Path(os.environ["X"])
config = read(root / "configs/protocol.json")
groups = ["main", "irregular", "natural", "high", "control", "cross"]
methods = ["M0", "B2", "D1", "D2", "D3", "O", "O-D3"]


@lru_cache(None)
def data(sat, k):
    if k == "irregular":
        return irregular(sat)
    if k in ("main", "natural"):
        return cases(sat)
    z = locked(k)
    z["q"] = z["target"]
    return z


def indices(sat, k):
    if k == "main":
        return range(4, 34)
    if k == "natural":
        return [1, 2]
    return range(len(data(sat, k)["t"]))


@lru_cache(None)
def fields(sat, k, m):
    if k in ("main", "natural"):
        return cached(sat, "conditional" if m == "C" else "unconditional")
    if k == "irregular":
        return np.stack(
            [np.load(work / f"{sat}_irregular_{m}_M0_{s}.npy") for s in seeds]
        )
    return data(sat, k)["h" if m == "C" else "f"].transpose(1, 0, 2, 3)


def get(sat, k, i):
    d = data(sat, k)
    y, v, q, o, c, t = [d[h][i] for h in ["y", "v", "q", "o", "c", "t"]]
    assert not (v & q).any() and np.isfinite(y[v | q]).all()
    return y.astype(float), v, q & b[:, None], o, c, t


def legacy(y, v, q, c):
    near, edge, core, dist, ix = geometry(q, v, c)
    seams = list(regular_seams(q, v, c)) if np.isfinite(c) else []
    pairs = edge_pairs(q, v)
    truth = profile_series(y, q)

    def score(z):
        z = z.astype(float)
        valid = eligible_profiles(y, q, z[None])
        zz = profile_series(z, q)
        w = valid & edge.any(0) & np.isfinite(truth[1] + zz[1])
        r = dict(
            rmse=np.sqrt(np.mean((z[q] - y[q]) ** 2)),
            width=np.nanmean(abs(truth[1][w] - zz[1][w])),
        )
        for h, mask in [("centre05", near), ("centre1", edge), ("core", core)]:
            r[h] = np.nanmean(
                abs(profile_series(y, mask)[0] - profile_series(z, mask)[0])
            )
        r.update(gradient(y, z, pairs, ix, near))
        r.update(seam_metrics(y, z, seams))
        return r

    return score


def zeros():
    import netCDF4 as nc

    result = []
    for i, r in enumerate(read(C / "ssusi/cases.json")):
        if i not in [1, 2] and i < 4:
            continue
        with nc.Dataset(r["path"]) as f:
            f.set_auto_mask(False)
            ut = f["UT_N"][:].astype(float)
            covered = (ut > 0) & (ut <= 24)
            sec = r["t"]
            rel = (ut * 3600 - sec + 43200) % 86400 - 43200
            la = f["LATITUDE_GEOMAGNETIC_GRID_MAP"][:]
            lt = f["MLT_GRID_MAP"][:]
            y = f["ENERGY_FLUX_NORTH_MAP"][:]
            a = covered & (la >= 50) & (la <= 90) & (lt >= 0) & (lt <= 24)
            if i >= 4:
                a &= abs(rel) <= 1800
            good = a & np.isfinite(y) & (y >= 0) & (y < 1e20)
            z = good & (y == 0)
            result.append(
                dict(
                    index=i,
                    raw=good.sum(),
                    zero=z.sum(),
                    invalid=(a & ~good).sum(),
                    outside_zero=((~covered) & (y == 0)).sum(),
                    zero_no_energy=(
                        z & (f["ELECTRON_MEAN_NORTH_ENERGY_MAP"][:] == 0)
                    ).sum(),
                    threshold=f["ELECTRON_ENERGY_FLUX_THRESHOLDS"][:].min(),
                    north_flag=int(f["NORTH_DATA_QUALITY"][...]),
                )
            )
    d = pd.DataFrame(result)
    d.to_pickle(cache / "quality.pkl")
    print(d.query("index>=4").sum().to_dict())


def verify():
    assert config["seeds"] == list(seeds)
    old = pd.read_pickle(work / "cases.pkl")
    out = []
    for sat in years:
        for m in ("conditional", "unconditional"):
            assert (
                digest(A / f"{years[sat]}_{m}/best.pt")
                == read(C / sat / (m + ".json"))["sha256"]
            )
        main = set(data(sat, "main")["t"][4:] // 86400)
        used = set(main) | set(data(sat, "natural")["t"][1:3] // 86400)
        for k in groups[:3] if sat == "polar" else groups:
            d = data(sat, k)
            days = set(d["t"][list(indices(sat, k))] // 86400)
            print(sat, k, len(days), len(days & main), len(days & used), flush=True)
            if k in groups[3:]:
                assert not days & used
                used.update(days)
            for i in indices(sat, k):
                y, v, q, o, c, t = get(sat, k, i)
                if k == "natural":
                    print(sat, i, utc(t))
                    continue
                if k not in ("main", "irregular"):
                    continue
                fn = legacy(y, v, q, c)
                for m in "CU":
                    for j, z in enumerate(fields(sat, k, m)[:, i]):
                        assert np.array_equal(z[v], y[v])
                        for mode, p in [
                            ("M0", z),
                            ("B2", transition(y, v, z)),
                            ("O", np.where(v, y, o)),
                        ]:
                            out.append(
                                dict(
                                    sat=sat,
                                    kind=k,
                                    case=i,
                                    method=mode,
                                    model=m,
                                    **fn(p),
                                )
                            )
    keys = ["sat", "kind", "case", "method", "model"]
    a = pd.DataFrame(out).groupby(keys).mean()
    a.to_pickle(cache / "baseline.pkl")
    old = old.set_index(keys).loc[a.index]
    for h in ["centre05", "width", "slope", "rmse", "core", "gradient"]:
        print(h, np.nanmax(abs(a[h] - old[h])))
        assert np.allclose(a[h], old[h], atol=1e-6, equal_nan=True), h
    print(
        a.reset_index()
        .query("kind=='main'")
        .groupby(["sat", "model", "method"])[
            ["centre05", "width", "slope", "rmse", "core"]
        ]
        .mean()
    )


if __name__ == "__main__":
    zeros()
    verify()
