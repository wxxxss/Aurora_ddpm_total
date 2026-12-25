"""I/O boundary: inference inputs never contain the target or original support."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

from .io import LAT, MLT, catalog, digest, history, require, sha, ssusi, utc
from .scripts.generate_ovation import read

LAT2, MLT2 = np.meshgrid(LAT, MLT, indexing="ij")
BAND = (LAT >= 60) & (LAT <= 80)
L, T = np.deg2rad(LAT2), MLT2 * np.pi / 12
AREA = np.cos(L)
XYZ = np.stack([AREA * np.cos(T), AREA * np.sin(T), np.sin(L)], -1)


def sector(center, w, local=False):
    d = (MLT2 - center + 12) % 24 - 12
    return (d >= -w / 2) & (d < w / 2) & (BAND[:, None] if local else True)


def mask(s, c, seed, orbit=None):
    rng = np.random.default_rng(seed)
    widths = c["widths"]
    p = np.array(c["weights"], float)
    centers = (
        [c["center"]] if c["center"] >= 0 else rng.permutation(np.arange(0, 24, 0.5))
    )
    candidates = []
    for w in widths:
        if w == "orbit":
            candidates.append(
                [] if orbit is None else [np.roll(orbit, int(rng.integers(96)), 1)]
            )
        elif w == "multi":
            candidates.append([sector(j, 2) | sector(j + 10, 2) for j in centers[:8]])
        elif w == "irregular":
            candidates.append([sector(j + np.sin(LAT2 / 3), 4) for j in centers[:8]])
        else:
            candidates.append([sector(j, w, c["kind"] != "full") for j in centers])
    first = int(rng.choice(len(p), p=p / p.sum()))
    viable = []
    for i, group in enumerate(candidates):
        if not p[i]:
            continue
        for h in group:
            q = h & s
            if min(q.sum(), (s & ~h).sum()) >= c["minimum"] and (
                c["kind"] != "v2" or q.sum() >= 0.5 * h.sum()
            ):
                viable.append((i, h))
                break
    require(viable, "no feasible masks")
    ids = [i for i, h in viable]
    chosen = first if first in ids else int(rng.choice(ids, p=p[ids] / p[ids].sum()))
    h = dict(viable)[chosen]
    return h, str(widths[chosen]), int(chosen != first)


def geometry(g, k, threshold):
    f = np.where(k, g, 0) * AREA * BAND[:, None]
    total = f.sum(0)
    ok = k[BAND].all(0) & (np.where(k, g, 0)[BAND].max(0) >= threshold) & (total > 0)
    p = f / np.maximum(total, 1e-12)
    center = (p * LAT2).sum(0)
    delta = LAT2 - center
    width = np.sqrt((p * delta**2).sum(0))
    trend = np.roll(center, -4) - center
    continuous = np.logical_and.reduce([np.roll(ok, -i) for i in range(5)])
    return dict(
        profile=p * ok,
        center=np.where(ok, center, np.nan),
        width=np.where(ok, width, np.nan),
        offset=np.where(ok, delta, np.nan),
        trend=np.where(continuous, trend, np.nan),
        valid=ok,
        trend_valid=continuous,
    )


def context(g, k):
    result = []
    for region in [k] + [k & (MLT2 >= a) & (MLT2 < a + 6) for a in (0, 6, 12, 18)]:
        f = g[region]
        v = f[f > 0]
        w = AREA[region]
        result.extend(
            [
                bool(f.size),
                bool(v.size),
                region.sum() / k.size,
                (f == 0).mean() if f.size else 0,
                np.log1p(f @ w / max(w.sum(), 1e-8)),
            ]
        )
        result.extend(
            np.log1p(np.quantile(v, [0.5, 0.75, 0.9, 0.95, 0.99]))
            if v.size
            else [0] * 5
        )
        result.extend([(f > t).sum() / max(f.size, 1) for t in (0.2, 0.5, 1.0)])
    return np.asarray(result, np.float32)


def inputs(c, flux, known, query=None, *, prior=None, activity=None, pixel_time=None):
    m, d = c["model"], c["data"]
    k = np.asarray(known, bool)
    query = ~k if query is None else np.asarray(query, bool)
    require(
        k.shape == flux.shape == query.shape == (80, 96) and not (k & query).any(),
        "query overlap/grid",
    )
    g = np.where(k, flux, 0).astype("f")
    require(np.isfinite(g).all() and g.min() >= 0, "invalid observation")
    distance = (
        np.rad2deg(2 * np.arcsin(np.clip(cKDTree(XYZ[k]).query(XYZ)[0] / 2, 0, 1)))
        if k.any()
        else np.full(k.shape, 180.0)
    )
    cov = uniform_filter(k.astype(float), size=5, mode=("nearest", "wrap"))
    available = dict(
        flux=np.log1p(g),
        known=k,
        lat=(LAT2 - 70) / 20,
        sin=np.sin(T),
        cos=np.cos(T),
        distance=distance / 40,
        coverage=cov,
    )
    if "time" in d["features"]:
        require(
            pixel_time is not None and pixel_time.shape == g.shape,
            "trusted relative pixel seconds required",
        )
        ok = k & np.isfinite(pixel_time)
        available.update(time=np.where(ok, pixel_time / 3600, 0), time_valid=ok)
    b = dict(
        x=np.stack([available[x] for x in d["features"]]),
        known=g[None],
        k=k[None],
        query=query[None],
        support=np.stack([k, distance / 40, cov]),
    )
    if m["context"]:
        b["context"] = context(g, k)
    if m["geometry"] != "none":
        if m["geometry"] == "matched":
            require(
                prior is not None
                and prior.shape == g.shape
                and np.isfinite(prior).all()
                and prior.min() >= 0,
                "missing matched prior",
            )
            geom = geometry(prior, np.ones_like(k), d["threshold"])
        else:
            geom = geometry(g, k, d["threshold"])
        geom["center"] = (geom["center"] - 70) / 20
        for key in ["width", "offset", "trend"]:
            geom[key] = geom[key] / 20
        b["geo"] = np.stack(
            [
                np.broadcast_to(np.nan_to_num(geom[x]), g.shape)
                for x in m["geometry_features"]
            ]
        )
    if c["activity"]["mode"] != "none":
        require(
            activity is not None and np.isfinite(activity).all(),
            "encoded history + mask required",
        )
        b["activity"] = activity
    return {
        n: torch.from_numpy(
            np.ascontiguousarray(v, dtype=bool if n in ("k", "query") else np.float32)
        )
        for n, v in b.items()
    }


@lru_cache(2)
def chunk(p, h):
    require(sha(p) == h, "OVATION changed")
    return read(p)[0]


def index(root, mode, smoke):
    out = {}
    versions = set()
    for path in sorted((Path(root) / mode).glob("*/*.npz")):
        _, meta = read(path)
        policy = meta["policy"]
        if policy["smoke"] != smoke:
            continue
        require(policy["mode"] == mode, "mode")
        versions.add(
            digest(
                {
                    k: v
                    for k, v in policy.items()
                    if k not in ["start", "stop", "chunk", "retries"]
                }
            )
        )
        h = sha(path)
        for i, r in enumerate(meta["rows"]):
            if not r["valid"]:
                continue
            require(r["case"] not in out, "duplicate prior")
            out[r["case"]] = (path, h, i, r)
    require(out and len(versions) == 1, "missing or mixed OVATION data")
    return out


def prepare(c, smoke=False):
    d = c["data"]
    p0 = c["experiment"]["stage"] == "geometry"
    years = d["train_years"] + d["validation_years"]
    if p0:
        entries = index(d["ovation"], "continuous", smoke)
        rows = sorted(
            [dict(time=utc(v[3]["utc"]), case=k, prior=v) for k, v in entries.items()],
            key=lambda r: r["time"],
        )
    else:
        rows = catalog(d["corpus"], years)
        if c["model"]["geometry"] == "matched":
            priors = index(d["ovation"], "acquisition_matched", smoke)
            for r in rows:
                if r["case"] in priors:
                    entry = priors[r["case"]]
                    require(
                        entry[3]["source_sha"] == r["sha"]
                        and utc(entry[3]["utc"]) == r["time"],
                        "prior identity",
                    )
                    r["prior"] = entry
            print("matched", sum("prior" in r for r in rows), "of", len(rows))
            rows = [r for r in rows if "prior" in r]
    train, val = (
        [r for r in rows if r["time"].year in d[key]]
        for key in ["train_years", "validation_years"]
    )
    if smoke:
        train = train[:3]
        val = val[:2]
    else:
        require(
            {r["time"].year for r in train + val} == set(years),
            "missing data for configured years",
        )
    require(train and (smoke or val), "empty split")
    stats = {}
    if c["activity"]["mode"] != "none":
        n = len(c["activity"]["fields"])
        total = np.zeros(n)
        sq = total.copy()
        counts = total.copy()
        for r in train:
            a = history(d["omni"], r, c["activity"])
            total += np.nansum(a, 0)
            sq += np.nansum(a * a, 0)
            counts += np.isfinite(a).sum(0)
        require((counts > 0).all(), "no train measurements for requested variable")
        mean = total / counts
        stats = dict(
            mean=mean.tolist(),
            std=np.sqrt(np.maximum(sq / counts - mean**2, 1e-8)).tolist(),
            counts=counts.tolist(),
        )
    print("split", len(train), len(val), "activity", stats)
    identity = digest(
        [(r["case"], r.get("sha"), r.get("prior", [0, None])[1]) for r in train + val]
    )
    return (
        Dataset(c, train, stats, True),
        Dataset(c, val, stats, False),
        identity,
        stats,
    )


class Dataset(torch.utils.data.Dataset):
    def __init__(self, c, rows, stats, training):
        self.c, self.rows, self.stats, self.training = c, rows, stats, training
        self.epoch = 0
        self.indices = []
        if not training and c["data"]["masking"]["kind"] == "v2":
            for i, r in enumerate(rows):
                self.indices.extend(
                    (i, j) for j, x in enumerate(ssusi(r)[2]) if x.any()
                )

    def __len__(self):
        return len(self.indices) if self.indices else len(self.rows)

    def __getitem__(self, i):
        i, j = self.indices[i] if self.indices else (i, None)
        r = self.rows[i]
        c = self.c
        d = c["data"]
        h = d["masking"]
        prior = None
        seed = int(
            digest(
                [
                    c["experiment"]["seed"],
                    r["case"],
                    self.epoch if self.training else "val",
                ]
            )[:16],
            16,
        )
        if "prior" in r:
            p, key, num, _ = r["prior"]
            prior = chunk(p, key)[num]
        if c["experiment"]["stage"] == "geometry":
            g = prior
            s = np.ones_like(g, bool)
        else:
            g, s, fixed = ssusi(r)
        if j is not None:
            hide = fixed[j]
            kind = str(2**j)
            fallback = 0
        else:
            orbit = None
            if "orbit" in h["widths"] and len(self.rows) > 1 and "path" in r:
                orbit = ssusi(self.rows[(i + 1) % len(self.rows)])[1]
            hide, kind, fallback = mask(s, h, seed, orbit)
        q = s & hide
        k = s & ~hide
        require(
            q.any() and k.any() and np.array_equal(q | k, s) and not (q & k).any(),
            "invalid partition",
        )
        a = None
        if self.stats:
            raw = history(d["omni"], r, c["activity"])
            ok = np.isfinite(raw)
            a = np.concatenate(
                [np.where(ok, (raw - self.stats["mean"]) / self.stats["std"], 0), ok], 1
            )
        x = inputs(c, g, k, prior=prior, activity=a)
        # Q is loss-only. The deployment query covers all unknown pixels.
        # Same latitude, up to half an MLT day on each side.
        side = np.logical_or.reduce([np.roll(k, z, 1) for z in range(1, 48)])
        other = np.logical_or.reduce([np.roll(k, -z, 1) for z in range(1, 48)])
        counts = np.array(
            [
                (q & side & other).sum(),
                (q & (side ^ other)).sum(),
                (q & ~side & ~other).sum(),
            ]
        )
        return (
            x,
            torch.tensor(np.where(s, g, 0)[None], dtype=torch.float32),
            torch.from_numpy(q[None]),
            kind,
            fallback,
            counts,
        )
