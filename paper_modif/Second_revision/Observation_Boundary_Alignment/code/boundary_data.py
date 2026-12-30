"""Load locked cases and construct masks using only permitted observations."""

import json, os
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from common import (
    A,
    C,
    check,
    read,
    seeds,
    tag,
    digest,
    lat,
    mlt,
    b,
    gapcol,
    utc,
    years,
)
from inputs import load as locked
from extensions import central

root = Path(__file__).resolve().parents[1]
work = Path(os.environ["Z"])
cfg = read(root / "configs/protocol.json")
maskcfg = cfg["mask"]
shape = (80, 96)
ll, tt = np.meshgrid(lat, mlt, indexing="ij")
theta = tt * np.pi / 12
phi = np.deg2rad(ll)
xyz = np.stack(
    [np.cos(phi) * np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi)], -1
)
xyz[xyz == 0] = 0


def cycle(x):
    return (x + 12) % 24 - 12


def neighbours(mask):
    points = np.flatnonzero(mask)
    if not len(points):
        return np.full(shape, np.inf), np.zeros(shape, dtype=int)
    d, i = cKDTree(xyz.reshape(-1, 3)[points]).query(xyz)
    return 2 * maskcfg["earth_km"] * np.arcsin(np.clip(d / 2, 0, 1)), points[i]


def fronts(v, c, hours=1):
    if np.isfinite(c):
        ids = gapcol(c)
        n = int(4 * hours)
        d = v.copy()
        d[:] = False
        # Include the original observed side of the gap, beyond any guard column.
        for start, step in [(ids[0], -1), (ids[-1], 1)]:
            cols = (start + step * np.arange(1, 13)) % 96
            # Polar guard is explicitly represented by the empty adjacent column.
            first = 1 + int(not v[:, cols[0]].any())
            first = min(first, 2)
            d[:, cols[first - 1 : first - 1 + n]] = v[
                :, cols[first - 1 : first - 1 + n]
            ]
        return d
    dist, _ = neighbours(~v)
    can = v & (dist <= maskcfg["overlap_km"])
    limit = int((1 - maskcfg["keep_fraction"]) * v.sum())
    if can.sum() > limit:
        inds = np.flatnonzero(can)
        order = inds[np.argsort(dist.ravel()[inds], kind="stable")[:limit]]
        can[:] = False
        can.ravel()[order] = True
    return can


def masks(y, v, o, c, sat):
    assert np.isfinite(y[v]).all()
    visible = np.where(v, y, 0)
    weak = v & (visible < maskcfg["threshold"])
    historical = weak if sat == "polar" else weak & (o > 0)
    band = fronts(v, c)
    return dict(
        M1=v & ~historical, M1uniform=v & ~weak, M2=v & ~(weak & band), M3=v & ~band
    )


@lru_cache(None)
def cases(sat):
    rows, a = check(sat)
    d = locked(sat)
    y = a["truth"].copy()
    v = a["known"].copy()
    v[[0, 3]] = False
    y[4:] = d["y"]
    v[4:] = d["v"]
    o = a["ref"]
    t = np.array([r["t"] for r in rows])
    c = np.array([np.nan if i < 4 else r["c"] for i, r in enumerate(rows)])
    q = np.zeros_like(v)
    q[4:] = d["target"]
    assert np.array_equal(t[4:], d["t"]) and np.array_equal(o[4:], d["o"])
    assert not (v & q).any() and np.isfinite(y[q]).all()
    assert [rows[i]["kind"] for i in cfg["illustration_rows"]["natural"]] == [
        "quiet",
        "strong",
    ]
    assert rows[cfg["illustration_rows"]["controlled"][sat]]["kind"] == "holdout"
    if sat == "ssusi":
        _, u = central(False)
        assert np.array_equal(a["wind"], u["wind"]) and np.array_equal(
            y[4:], u["truth"][4:], equal_nan=True
        )
    return dict(y=y, v=v, q=q, o=o, t=t, c=c, wind=a["wind"])


def links(a, b):
    best = np.count_nonzero(a & np.roll(b, 1, 1)) + np.count_nonzero(
        a & np.roll(b, -1, 1)
    )
    return best + np.count_nonzero(a[1:] & b[:-1]) + np.count_nonzero(a[:-1] & b[1:])


@lru_cache(None)
def irregular(sat):
    d = cases(sat)
    pool = sorted(range(4, 34), key=lambda i: d["t"][i])
    keep = []
    masks = []
    days = {}
    for i in pool:
        date = int(d["t"][i] // 86400)
        if days.get(date, 0) >= (2 if sat == "polar" else 1):
            continue
        support = np.isfinite(d["y"][i])
        options = []
        for j in pool:
            if d["t"][j] // 86400 == date:
                continue
            vv = support & np.isfinite(d["y"][j])
            qq = support & ~vv
            if min(vv[b].sum(), qq[b].sum()) < 220:
                continue
            bright = np.where(support, d["y"][i], 0) > 0.2
            edges = links((vv & bright)[b], (qq & bright)[b])
            if edges < 8 or (vv & bright)[b].sum() < 30:
                continue
            options.append((edges, min(vv[b].sum(), qq[b].sum()), -j, vv))
        if options:
            keep.append(i)
            masks.append(max(options, key=lambda x: x[:3])[-1])
            days[date] = days.get(date, 0) + 1
    # Allocate dates first, then use at most a second event per date.
    sel = sorted(
        range(len(keep)),
        key=lambda i: (
            sum(d["t"][j] // 86400 == d["t"][keep[i]] // 86400 for j in keep[:i]),
            i,
        ),
    )[: maskcfg["irregular_cases"]]
    ids = np.array([keep[i] for i in sel])
    result = {k: x[ids].copy() for k, x in d.items()}
    result.update(
        v=np.array([masks[i] for i in sel]), c=np.full(len(ids), np.nan), index=ids
    )
    result["q"] = np.isfinite(result["y"]) & ~result["v"]
    assert len(ids) >= 10
    return result


def variants(sat, d, irreg=False):
    names = (
        ["M0", "M3"] if irreg else ["M1", "M1uniform", "M2", "M3", "M3short", "M3long"]
    )
    out = {name: [] for name in names}
    for i, (y, v, o, c) in enumerate(zip(d["y"], d["v"], d["o"], d["c"])):
        mm = masks(y, v, o, c, sat)
        mm.update(
            M0=v,
            M3short=v & ~fronts(v, c, 0.5) if np.isfinite(c) else mm["M3"],
            M3long=v & ~fronts(v, c, 1.5) if np.isfinite(c) else mm["M3"],
        )
        altered = np.where(d["q"][i], 9999, y)
        for name, w in masks(altered, v, o, c, sat).items():
            assert np.array_equal(w, mm[name])
        for name in names:
            w = mm[name]
            assert not (w & d["q"][i]).any() and not (w & ~v).any()
            out[name].append(w)
    return {name: np.array(vals) for name, vals in out.items()}


@lru_cache(None)
def cached(sat, mode):
    z = np.stack(
        [np.load(C / sat / (tag(mode, s) + ".npz"))["observed"] for s in seeds]
    )
    z[:, 4:] = locked(sat)["f" if mode == "unconditional" else "h"].transpose(
        1, 0, 2, 3
    )
    return z
