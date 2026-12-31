"""Development-only catalog and UTC drivers. No dependency on experiment reports."""

import hashlib
import json
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

LAT = np.linspace(50.0, 90.0, 80)
MLT = np.arange(96) * 0.25
TRAIN = (2006, 2010, 2011, 2012, 2013, 2014)
VAL = (2007, 2015)
SOLAR = ["Bx", "By", "Bz", "Vsw", "Pdyn"]
FIELDS = dict(
    zip(
        SOLAR + ["AL", "AU", "SYM-H", "PC", "F10.7", "Kp"],
        [
            "BX_GSE",
            "BY_GSM",
            "BZ_GSM",
            "flow_speed",
            "Pressure",
            "AL_INDEX",
            "AU_INDEX",
            "SYM_H",
            "PC_N_INDEX",
            "F10_7",
            "Kp",
        ],
    )
)
UNITS = dict(
    zip(FIELDS, ["nT", "nT", "nT", "km/s", "nPa", "nT", "nT", "nT", "mV/m", "sfu", "1"])
)


@contextmanager
def locked(path):
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for x in iter(lambda: f.read(1048576), b""):
            h.update(x)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str, allow_nan=False).encode()
    ).hexdigest()


def atomic(path, write):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            Path(f.name).unlink()
            raise
    os.replace(f.name, path)


def utc(t):
    d = datetime.fromisoformat(str(t).replace("Z", "+00:00"))
    return d.astimezone(timezone.utc).replace(tzinfo=None) if d.tzinfo else d


def seconds(t):
    return int((utc(t) - datetime(1970, 1, 1)).total_seconds())


def allowed(d):
    return d.year in TRAIN + VAL and (d.year, d.month) != (2006, 1)


# Years opened by an explicit generator configuration (e.g. historical extension).
# Empty by default so the modelling split above stays the only readable range.
GENERATION = frozenset()


def allowed_generation(d):
    """Calendar gate for generator inputs: split years plus explicitly opened years."""
    return allowed(d) or d.year in GENERATION


def catalog(root, years):
    rows = []
    seen = set()
    for sub in ["5b_full_qc", "6a_expanded_corpus"]:
        if not any((y < 2010) == (sub == "5b_full_qc") for y in years):
            continue
        base = (Path(root) / sub).resolve()
        with (base / "manifest.jsonl").open() as f:
            data = [json.loads(line) for line in f if line.strip()]
        counts = Counter(r["case"] for r in data)
        for r in data:
            if not r.get("npz") or counts[r["case"]] != 1:
                continue
            start, end = map(utc, [r["start"], r["end"]])
            if start.year not in years:
                continue
            name = r["case"]
            role = "train" if start.year in TRAIN else "validation"
            require(
                allowed(start)
                and start < end
                and start.strftime("%Y-%m") == r["month"] == end.strftime("%Y-%m")
                and role == r["role"]
                and r["qc_status"] == "pass",
                "split/QC mismatch " + name,
            )
            path = (base / r["npz"]).resolve()
            require(
                path.is_relative_to(base)
                and path.relative_to(base).parts == (role, r["month"], name + ".npz")
                and name not in seen,
                "identity " + name,
            )
            seen.add(name)
            rows.append(
                dict(
                    case=name,
                    start=start,
                    end=end,
                    time=start + (end - start) / 2,
                    path=path,
                    sha=r["npz_sha256"],
                    complete=r["solar_status"] == "raw_complete",
                )
            )
    return sorted(rows, key=lambda r: r["time"])


def ssusi(r):
    p = r["path"]
    require(sha(p) == r["sha"], "source changed " + str(p))
    with np.load(p, allow_pickle=False) as a:
        g = a["flux"]
        s = a["observed"].astype(bool)
        require(
            g.shape == s.shape == (80, 96)
            and np.array_equal(a["mlat"], LAT)
            and np.array_equal(a["mlt"], MLT)
            and np.array_equal(s, a["native_count"] > 0),
            "SSUSI grid",
        )
        require(
            np.isfinite(g[s]).all() and (g[s] >= 0).all() and np.isnan(g[~s]).all(),
            "SSUSI support",
        )
        return g, s, a["holdout"].astype(bool)


def check_ticks(t, y, m):
    require(
        len(t) > 0
        and (np.diff(t) > 0).all()
        and (t % 300 == 0).all()
        and (
            t.astype("datetime64[s]").astype("datetime64[M]")
            == np.datetime64(f"{y}-{m:02d}")
        ).all(),
        "duplicate, reversed or misdated UTC",
    )


@lru_cache(6)
def month(root, y, m):
    import cdflib
    from aurora_v2.scripts.stage5b_prepare import clean_channel

    require(allowed_generation(datetime(y, m, 1)), "reserved month")
    pattern = f"omni_hro2_5min_{y}{m:02d}01_v*.cdf"
    paths = set(Path(root).glob(pattern)) | set((Path(root) / str(y)).glob(pattern))
    require(len(paths) <= 1, "ambiguous CDF version")
    if not paths:
        return {}, {}, "absent"
    p = paths.pop()
    c = cdflib.CDF(str(p))
    try:
        d = cdflib.cdfepoch.to_datetime(c.varget("Epoch")).astype("datetime64[ns]")
        t = d.astype("datetime64[s]").astype("int64")
        require(
            not np.isnat(d).any() and (d == t.astype("datetime64[s]")).all(),
            "Epoch precision",
        )
        check_ticks(t, y, m)
        fields = {}
        for k, n in FIELDS.items():
            if n not in c.cdf_info().zVariables:
                continue
            attrs = c.varattsget(n)
            require(str(attrs["UNITS"]).strip() == UNITS[k], "unexpected unit " + n)
            lo, hi = {"Vsw": (0, 3000), "Pdyn": (0, 1000), "Kp": (0, 9)}.get(
                k, (-1e5, 1e5)
            )
            v = clean_channel(c.varget(n), attrs, lo, hi, k == "Vsw")
            require(len(v) == len(t), "CDF length")
            fields[k] = v
        return dict(zip(t, range(len(t)))), fields, sha(p)
    finally:
        if hasattr(c, "close"):
            c.close()


def drivers(root, ticks, names):
    x = np.full((len(ticks), len(names)), np.nan)
    sources = {}
    for i, t in enumerate(ticks):
        d = datetime.fromtimestamp(int(t), timezone.utc).replace(tzinfo=None)
        if not allowed_generation(d):
            continue
        pos, fields, h = month(root, d.year, d.month)
        sources[d.strftime("%Y-%m")] = h
        if t in pos:
            for j, k in enumerate(names):
                if k in fields:
                    x[i, j] = fields[k][pos[t]]
    return x, sources


def interval(r):
    return np.arange(
        (seconds(r["start"]) + 299) // 300 * 300, seconds(r["end"]) + 1, 300
    )


def history(root, r, c):
    fields = c["fields"]
    mean = c["mode"] == "mean"
    # Acquisition mean is explicitly retrospective. Histories end at or before the reference.
    ticks = (
        interval(r)
        if mean
        else seconds(r["time"]) // 300 * 300
        - np.arange(c["points"])[::-1] * 60 * c["minutes"]
    )
    x, _ = drivers(root, ticks, fields)
    if mean:
        x = np.where(np.isfinite(x).all(0), x.mean(0), np.nan)[None, :]
    return x
