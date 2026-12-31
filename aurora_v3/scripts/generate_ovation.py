"""Auditable OVATION Prime 2010 generation. Run as a module from repo root."""

import argparse
import ast
import json
import math
import multiprocessing as mp
import os
import time
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import yaml

from .. import io as _io
from ..io import (
    LAT,
    MLT,
    SOLAR,
    TRAIN,
    VAL,
    allowed,
    atomic,
    catalog,
    digest,
    drivers,
    interval,
    locked,
    require,
    seconds,
    sha,
    utc,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs/data/ovation.yaml"
UNIT = "erg cm^-2 s^-1"


def config(path):
    c = yaml.safe_load(DEFAULT.read_text())
    opt = yaml.safe_load(Path(path).read_text())
    require(not set(opt) - set(c), "unknown field")
    c.update(opt)
    for k in ["omni", "output", "corpus"]:
        c[k] = os.path.expandvars(c[k])
    require(
        c["mode"] in ["continuous", "acquisition_matched"]
        and c["driver"]
        in ["instantaneous", "acquisition_mean_ec", "historical_weighted_ec"],
        "strategy",
    )
    require(
        c["mode"] != "continuous" or c["driver"] != "acquisition_mean_ec",
        "mean requires acquisition",
    )
    require(
        c["components"]
        and len(set(c["components"])) == len(c["components"])
        and set(c["components"]) <= {"diff", "mono"},
        "unverified components",
    )
    for k in ["chunk", "minutes", "retries", "workers"]:
        require(type(c[k]) is int and c[k] >= int(k != "retries"), k)
    require(
        c["minutes"] % 5 == 0
        and 0 <= c["negative_tolerance"] <= 1e-5
        and 0 < c["max_integral_change"] < 1,
        "grid limits",
    )
    w = np.array(c["history_weights"], float)
    require(
        w.ndim == 1 and np.isfinite(w).all() and (w >= 0).all() and w.sum() > 0,
        "weights",
    )
    g = c["generation_years"]
    require(
        g is None
        or (
            isinstance(g, list)
            and len(g) == 2
            and all(type(y) is int for y in g)
            and 1995 <= g[0] <= g[1]
        ),
        "generation years",
    )
    return c


def open_years(c):
    g = c["generation_years"]
    _io.GENERATION = frozenset(range(g[0], g[1] + 1)) if g else frozenset()


def models(c):
    from auroramaps import ovation as ao

    # This upstream class auto-writes if the pickle is missing. Fail before constructing it.
    file = Path(ao.__file__)
    require(sha(file) == c["implementation_sha256"], "review changed implementation")
    assignments = [
        n.value
        for n in ast.walk(ast.parse(file.read_text()))
        if isinstance(n, ast.Assign)
        and any(getattr(t, "attr", None) == "premodel_directory" for t in n.targets)
    ]
    require(len(assignments) == 1, "ambiguous coefficient path")
    p = Path(ast.literal_eval(assignments[0])) / "all_premodel_python.p"
    require(sha(p) == c["coefficient_sha256"], "untrusted coefficients")
    return [ao.FluxEstimator(k, "electron energy flux") for k in c["components"]]


def regrid(lat, mlt, f, tol=1e-8):
    require(
        lat.shape == mlt.shape == f.shape == (80, 96)
        and np.allclose(lat, LAT[:, None], rtol=0, atol=1e-5),
        "wrong latitude or layout",
    )
    require(
        np.isfinite(mlt).all() and np.isfinite(f).all() and f.min() >= -tol,
        "invalid component",
    )
    v = np.maximum(f, 0)
    out = np.empty_like(f, dtype=float)
    seam = 0.0
    before = 0.0
    weight = np.cos(np.deg2rad(LAT))
    for i, (x, row) in enumerate(zip(mlt, v)):
        a = np.mod(x, 24)
        a[np.isclose(a, 24, rtol=0, atol=1e-5)] = 0
        idx = np.argsort(a)
        a = a[idx]
        row = row[idx]
        if np.allclose(a, MLT, atol=1e-5, rtol=0):
            out[i] = row
        else:
            src = np.linspace(0.0, 24.0, 96)[:-1]
            require(
                np.allclose(a, np.r_[0.0, src], rtol=0, atol=1e-5),
                "unknown periodic grid",
            )
            seam = max(seam, abs(row[0] - row[1]))
            row = np.r_[row[:2].mean(), row[2:]]
            out[i] = np.interp(MLT, src, row, period=24)
        before += row.mean() * weight[i]
    after = out.mean(1) @ weight
    p, j = np.unravel_index(v.argmax(), v.shape)
    q, k = np.unravel_index(out.argmax(), out.shape)
    return out, dict(
        seam=float(seam),
        integral_change=float((after - before) / max(before, 1e-12)),
        peak_before=[float(LAT[p]), float(mlt[p, j] % 24)],
        peak_after=[float(LAT[q]), float(MLT[k])],
        max_before=float(v.max()),
        max_after=float(out.max()),
        negative=int((f < 0).sum()),
    )


def newell(x):
    by, bz, v = x[:, 1:4].T
    return (
        v ** (4 / 3)
        * np.hypot(by, bz) ** (2 / 3)
        * abs(np.sin(np.arctan2(by, bz) / 2)) ** (8 / 3)
    )


def drive(c, r):
    t = seconds(r["time"]) // 300 * 300
    w = None
    if c["driver"] == "acquisition_mean_ec":
        ticks = interval(r)
        require(len(ticks) >= 2, "short acquisition")
    elif c["driver"] == "historical_weighted_ec":
        w = c["history_weights"]
        ticks = t - 300 * np.arange(len(w))[::-1]
    else:
        ticks = np.array([t])
    x, src = drivers(c["omni"], ticks, SOLAR)
    info = dict(ticks=ticks.tolist(), cdf=src)
    if not np.isfinite(x).all():
        return None, info
    info.update(solar=x.tolist(), ec=float(np.average(newell(x), weights=w)))
    return info["ec"], info


def calculate(c, r, estimators, ec):
    grids = []
    stats = {}
    for name, model in zip(c["components"], estimators):
        la, lt, f = model.get_flux_for_time(r["time"], ec)
        g, s = regrid(la, lt, f, c["negative_tolerance"])
        require(
            abs(s["integral_change"]) <= c["max_integral_change"],
            "excess integral change",
        )
        stats[name] = s
        grids.append(g)
    total = np.sum(grids, axis=0).astype("f")
    require(np.isfinite(total).all() and total.min() >= 0, "bad flux")
    return total, stats


def schedule(c):
    start, stop = map(utc, [c["start"], c["stop"]])
    require(
        start < stop
        and start.microsecond == stop.microsecond == 0
        and seconds(start) % 300 == seconds(stop) % 300 == 0,
        "UTC boundaries",
    )
    for y in range(start.year, (stop - timedelta(seconds=1)).year + 1):
        require(
            (y in TRAIN + VAL and start >= datetime(2006, 2, 1))
            or y in _io.GENERATION,
            "reserved range",
        )
    if c["mode"] == "acquisition_matched":
        return [
            r for r in catalog(c["corpus"], TRAIN + VAL) if start <= r["time"] < stop
        ]
    return [
        dict(
            time=datetime.fromtimestamp(t, timezone.utc).replace(tzinfo=None),
            case=str(t),
        )
        for t in range(seconds(start), seconds(stop), 60 * c["minutes"])
    ]


def read(path):
    require(
        sha(path) == path.with_suffix(".sha256").read_text().strip(), "corrupt chunk"
    )
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["meta"].item())
        flux = z["flux"]
        require(
            np.array_equal(z["mlat"], LAT)
            and np.array_equal(z["mlt"], MLT)
            and meta["unit"] == UNIT,
            "chunk schema",
        )
        require(
            flux.shape == (len(meta["rows"]), 80, 96) and flux.dtype == np.float32,
            "shape",
        )
        for x, r in zip(flux, meta["rows"]):
            require(
                (np.isfinite(x).all() and x.min() >= 0)
                if r["valid"]
                else np.isnan(x).all(),
                "chunk status",
            )
    return flux, meta


def layout(c, rows, smoke=False):

    root = Path(c["output"]).resolve()
    require(
        not root.is_relative_to(ROOT.parent) and "$" not in str(root),
        "external output required",
    )
    require(
        rows
        and len({r["time"] for r in rows})
        == len(rows)
        == len({r["case"] for r in rows}),
        "empty or duplicate",
    )
    policy = {
        k: v
        for k, v in c.items()
        if k not in ["omni", "corpus", "output", "workers"]
    }
    policy["generator"] = [sha(__file__), sha(ROOT / "io.py")]
    policy["smoke"] = smoke
    run = digest([policy, [(r["case"], r["time"], r.get("sha")) for r in rows]])
    folder = root / c["mode"] / run
    folder.mkdir(parents=True, exist_ok=True)
    return policy, run, folder


def write_chunks(c, rows, models_, policy, run, folder, offsets=None, guard=True):

    folder = Path(folder)
    with locked(folder / ".lock") if guard else nullcontext():
        for j in (range(0, len(rows), c["chunk"]) if offsets is None else offsets):
            batch = rows[j : j + c["chunk"]]
            path = folder / f"{j:08d}.npz"
            side = path.with_suffix(".sha256")
            fields = np.full((len(batch), 80, 96), np.nan, np.float32)
            old = {}
            if path.exists() and side.exists():
                fields, meta = read(path)
                require(
                    meta["run"] == run
                    and [r["case"] for r in meta["rows"]] == [r["case"] for r in batch],
                    "identity",
                )
                old = {r["case"]: r for r in meta["rows"]}
            results = []
            dirty = False
            for i, r in enumerate(batch):
                rec = dict(case=r["case"], utc=r["time"].isoformat(), valid=False)
                if "start" in r:
                    rec.update(
                        start=r["start"].isoformat(),
                        end=r["end"].isoformat(),
                        source_sha=r["sha"],
                    )
                prev = old.get(r["case"])
                if prev and prev["valid"]:
                    require(
                        drive(c, r)[1]["cdf"] == prev["driver"]["cdf"], "source changed"
                    )
                    results.append(prev)
                    continue
                dirty = True
                for _attempt in range(1 + c["retries"]):
                    try:
                        ec, rec["driver"] = drive(c, r)
                        if ec is None:
                            rec["error"] = "missing/invalid driver"
                            break
                        fields[i], rec["components"] = calculate(c, r, models_, ec)
                        rec["valid"] = True
                        rec.pop("error", None)
                        break
                    except (
                        ValueError,
                        FloatingPointError,
                        OSError,
                        RuntimeError,
                    ) as exc:
                        rec["error"] = str(exc)
                        time.sleep(0.05)
                results.append(rec)
            if dirty:
                meta = dict(
                    run=run,
                    policy=policy,
                    unit=UNIT,
                    grid="NH, seasonal N weights applied to N/S average",
                    fields=SOLAR,
                    units=["nT", "nT", "nT", "km/s", "nPa"],
                    rows=results,
                )
                if side.exists():
                    side.unlink()
                atomic(
                    path,
                    lambda f, fields=fields, meta=meta: np.savez(
                        f,
                        flux=fields,
                        mlat=LAT,
                        mlt=MLT,
                        meta=json.dumps(meta, allow_nan=False),
                    ),
                )
                atomic(side, lambda f, path=path: f.write(sha(path).encode()))
            saved, meta = read(path)
            require(np.array_equal(saved, fields, equal_nan=True), "roundtrip")
            print(path, sum(r["valid"] for r in results), "/", len(batch), flush=True)
            for f, r in zip(saved, results):
                if not r["valid"]:
                    print(r["utc"], r["error"])
                yield f, r


def chunks(c, rows, models_, smoke=False):
    policy, run, folder = layout(c, rows, smoke)
    yield from write_chunks(c, rows, models_, policy, run, folder)


def _shard(c, est, rows, policy, run, folder, offsets, failed, index):
    open_years(c)
    if est is None:
        est = models(c)
    bad = 0
    for _, r in write_chunks(c, rows, est, policy, run, folder, offsets, False):
        bad += not r["valid"]
    failed[index] = bad


def parallel(c, rows, est, workers):
    policy, run, folder = layout(c, rows)
    offsets = list(range(0, len(rows), c["chunk"]))
    n = min(workers, len(offsets))
    bounds = [(i * len(offsets)) // n for i in range(n + 1)]
    shards = [offsets[bounds[i] : bounds[i + 1]] for i in range(n)]
    fork = "fork" in mp.get_all_start_methods()
    ctx = mp.get_context("fork") if fork else mp.get_context("spawn")
    failed = ctx.Array("i", n, lock=False)
    with locked(folder / ".lock"):
        procs = [
            ctx.Process(
                target=_shard,
                args=(
                    c,
                    est if fork else None,
                    rows,
                    policy,
                    run,
                    str(folder),
                    shard,
                    failed,
                    i,
                ),
                daemon=True,
            )
            for i, shard in enumerate(shards)
        ]
        for proc in procs:
            proc.start()
        pending = list(procs)
        while pending:
            for proc in list(pending):
                if proc.is_alive():
                    continue
                pending.remove(proc)
                if proc.exitcode != 0:
                    for other in pending:
                        other.terminate()
                    for other in pending:
                        other.join()
                    raise ValueError(f"worker failed with exit code {proc.exitcode}")
            time.sleep(0.2)
    print(f"workers {n} over {len(offsets)} chunks", flush=True)
    return sum(failed)


def verify_direct(c, r, field, info):
    # Independent scalar Newell expression and scipy periodic endpoint interpolation
    from auroramaps.ovation import FluxEstimator
    from scipy.interpolate import interp1d

    t = r["time"]
    ticks = interval(r) if "start" in r else [seconds(t)]
    import cdflib

    # Read the exact Epoch and five columns again without using the V3 CDF mapping.
    values = []
    for tick in ticks:
        when = datetime.fromtimestamp(int(tick), timezone.utc)
        source = Path(c["omni"])
        pattern = when.strftime("omni_hro2_5min_%Y%m01_v*.cdf")
        paths = set(source.glob(pattern)) | set((source / str(when.year)).glob(pattern))
        require(len(paths) == 1, "direct source")
        cd = cdflib.CDF(str(paths.pop()))
        stamps = cdflib.cdfepoch.to_datetime(cd.varget("Epoch"))
        (j,) = np.flatnonzero(stamps == np.datetime64(int(tick), "s"))
        values.append(
            [
                float(cd.varget(key)[j])
                for key in ("BX_GSE", "BY_GSM", "BZ_GSM", "flow_speed", "Pressure")
            ]
        )
        if hasattr(cd, "close"):
            cd.close()
    x = np.array(values)
    np.testing.assert_array_equal(x, info["driver"]["solar"])
    ec = np.mean(
        [
            v ** (4 / 3)
            * ((math.hypot(y, z) - z) / 2) ** (4 / 3)
            / max(math.hypot(y, z), 1e-20) ** (2 / 3)
            for _, y, z, v, _ in x
        ]
    )
    require(np.isclose(ec, info["driver"]["ec"]), "independent Ec")
    total = 0
    for k in c["components"]:
        lat, lt, f = FluxEstimator(k, "electron energy flux").get_flux_for_time(t, ec)
        xx = np.linspace(0, 24, 96)
        require(
            np.allclose(lat, LAT[:, None]) and np.allclose((lt - xx + 12) % 24 - 12, 0),
            "raw grid",
        )
        f[:, 0] = f[:, -1] = (f[:, 0] + f[:, -1]) / 2
        total = total + interp1d(xx, f, axis=1)(MLT)
    np.testing.assert_allclose(total, field, atol=2e-6, rtol=2e-5)
    print("independent OK", r["case"], ec)


def smoke(c, est):
    require(
        c["driver"] == "instantaneous" and c["mode"] == "continuous",
        "smoke uses standard config",
    )
    rows = []
    require(
        4 <= len(c["smoke_anchors"]) <= 8 and c["smoke_acquisition_year"] in TRAIN,
        "smoke limits",
    )
    for day in c["smoke_anchors"]:
        for i in range(3):
            t = utc(day) + timedelta(minutes=5 * i)
            require(
                allowed(t) and seconds(t) % 300 == 0 and not t.microsecond, "smoke UTC"
            )
            if t not in [r["time"] for r in rows]:
                rows.append(dict(time=t, case=str(seconds(t))))
    matches = [
        r for r in catalog(c["corpus"], [c["smoke_acquisition_year"]]) if r["complete"]
    ][:3]
    for cfg, batch in [
        (c, sorted(rows, key=lambda r: r["time"])),
        (dict(c, mode="acquisition_matched", driver="acquisition_mean_ec"), matches),
    ]:
        good = 0
        for r, (f, info) in zip(batch, chunks(cfg, batch, est, True)):
            if not info["valid"]:
                continue
            good += 1
            if good <= 2:
                verify_direct(cfg, r, f, info)
                assert np.array_equal(
                    f, calculate(cfg, r, est, info["driver"]["ec"])[0]
                )
            print(
                info["utc"],
                np.mean(info["driver"]["solar"], 0).round(3),
                round(info["driver"]["ec"], 3),
                f.max(),
                f.mean(),
                (f > 0).mean(),
                LAT[np.argmax(f) // 96],
                [
                    (round(s["seam"], 5), round(s["integral_change"] * 100, 6))
                    for s in info["components"].values()
                ],
            )
        require(good >= (12 if cfg is c else 2), "too few valid observations")
        list(chunks(cfg, batch, est, True))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--workers", type=int)
    g = p.add_mutually_exclusive_group(required=True)
    for name in ["self-test", "preflight", "smoke", "run"]:
        g.add_argument("--" + name, action="store_true")
    arg = p.parse_args()
    c = config(arg.config)
    open_years(c)
    if arg.self_test:
        import unittest

        from ..tests.test_core import Grid

        require(
            unittest.TextTestRunner()
            .run(unittest.defaultTestLoader.loadTestsFromTestCase(Grid))
            .wasSuccessful(),
            "grid tests",
        )
        return
    require(Path(c["omni"]).is_dir(), "set AURORA_OMNI")
    est = models(c)
    if arg.smoke:
        return smoke(c, est)
    rows = schedule(c)
    require(rows, "empty range")
    if arg.preflight:
        from ..io import month

        months = sorted({(r["time"].year, r["time"].month) for r in rows})
        for y, m in months:
            ticks, fields, fingerprint = month(c["omni"], y, m)
            require(
                set(SOLAR) <= set(fields) and ticks, "missing CDF month or variables"
            )
            print(y, m, len(ticks), list(fields), fingerprint)
        print(
            len(rows),
            rows[0]["time"],
            rows[-1]["time"],
            drive(c, rows[0]),
            c["components"],
        )
        return
    workers = c["workers"] if arg.workers is None else arg.workers
    require(type(workers) is int and workers >= 1, "workers")
    if workers > 1:
        failed = parallel(c, rows, est, workers)
    else:
        failed = sum(not info["valid"] for _, info in chunks(c, rows, est))
    print("invalid", failed)
    require(not failed, "review failed timestamps before use or retry")


if __name__ == "__main__":
    main()
