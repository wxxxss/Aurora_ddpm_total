# 年度验证集独立性
# 方法　排除 1997 和 2006 年，在其余年份随机无放回抽取有效帧，分别按训练帧数四分之一截取验证集。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　prepare_years.py

"""Build a read-only local training cache for two calendar-year DDPM runs."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'prepare_years.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]


import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from aurora_v3.io import SOLAR, atomic, digest, require, seconds
from data.ovation_pairs import OvationRun

YEARS = (2006, 1997)


def bounds(year):
    return seconds(f"{year}-01-01"), seconds(f"{year + 1}-01-01")


def collect(offset):
    x, w, t = run.load(offset)
    positions = slots[(t - run.start) // 300]
    take = positions >= 0
    selected = positions[take]
    flux[selected] = np.log1p(x[take])
    solar[selected] = w[take]
    ticks[selected] = t[take]
    return len(selected)


def fit(ids, nval):
    lo, hi = np.inf, -np.inf
    for i in range(0, len(ids), 512):
        block = flux[ids[i : i + 512]]
        lo, hi = min(lo, float(block.min())), max(hi, float(block.max()))
    w = solar[ids]
    low = w.min(axis=0)
    span = w.max(axis=0).astype(float) - low
    span[span == 0] = 1.0
    return {
        "aurora": {"min": lo, "range": hi - lo or 1.0},
        "omni": {"min": low.tolist(), "range": span.tolist()},
        "fields": SOLAR,
        "train": len(ids),
        "validation": nval,
    }


def prepare(args):
    global run, slots, flux, solar, ticks
    folder = args.output
    folder.mkdir(exist_ok=False)
    # The reader requires a split for its legacy iterator. Only load() is used.
    run = OvationRun(args.data, "2016-01-01")
    times = run.start + np.arange(run.size) * 300
    training = {}
    eligible = np.ones(run.size, dtype=bool)
    for y in YEARS:
        start, end = bounds(y)
        ix = np.flatnonzero((times >= start) & (times < end))
        require(len(ix) == (end - start) // 300, "incomplete year")
        training[y] = ix
        eligible[ix] = False
    # A random permutation filtered for valid rows is uniform without replacement.
    # Read a generous prefix, then take the first n valid frames for each year.
    pool = np.random.default_rng(args.seed).permutation(np.flatnonzero(eligible))[
        :45000
    ]
    keep = np.concatenate([*training.values(), pool])
    slots = np.full(run.size, -1, dtype=np.int64)
    slots[keep] = np.arange(len(keep))

    def array(name, dtype, *dims):
        return np.lib.format.open_memmap(
            folder / (name + ".npy"), mode="w+", dtype=dtype, shape=(len(keep), *dims)
        )

    flux = array("log_flux", np.float32, 80, 96)
    solar = array("solar", np.float32, 5)
    ticks = array("ticks", np.int64)
    ticks[:] = -1
    offsets = np.unique(keep // run.chunk * run.chunk)
    print("Reading", len(offsets), "chunks", flush=True)
    with mp.get_context("fork").Pool(12) as workers:
        for i, _ in enumerate(workers.imap_unordered(collect, offsets, chunksize=4), 1):
            if i % 1000 == 0:
                print("checked", i, flush=True)
    for a in (ticks, flux, solar):
        a.flush()
    valid = ticks != -1
    require(np.array_equal(ticks[valid], times[keep[valid]]), "misaligned data")

    def valid_ids(ix):
        ids = slots[ix]
        return ids[valid[ids]]

    val = valid_ids(pool)
    for y in YEARS:
        ids = valid_ids(training[y])
        n = round(len(ids) / 4)
        require(0 < n <= len(val), "insufficient samples")
        chosen = val[:n]
        require(eligible[(ticks[chosen] - run.start) // 300].all(), "validation leak")
        norm = fit(ids, n)
        np.save(folder / f"train_{y}.npy", ids)
        np.save(folder / f"val_{y}.npy", chosen)
        meta = {
            "year": y,
            "run": run.run,
            "seed": args.seed,
            "norm": norm,
            "excluded_years": YEARS,
            "identity": digest(
                [
                    run.identity,
                    y,
                    args.seed,
                    ticks[ids].tolist(),
                    ticks[chosen].tolist(),
                ]
            ),
        }
        atomic(
            folder / f"{y}.json",
            lambda f, m=meta: f.write(json.dumps(m, allow_nan=False).encode()),
        )
        print(y, "train", len(ids), "val", n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    prepare(parser.parse_args())
