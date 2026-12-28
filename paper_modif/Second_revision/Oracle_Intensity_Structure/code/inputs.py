"""Oracle diagnostic using held-out truth. Not an operational prediction.
Set B to the previous intensity cache and W to a separate writable scratch directory.
Include Updated_Models, the previous adaptation code, the repo and paper_image/code on PYTHONPATH.
Run inputs.py, solve.py, tables.py, plot.py in order.
"""

import os, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from common import lat, mlt, b, kp, utc, gapcol, seeds

root = Path(__file__).resolve().parents[1]
prev = root.parent / "Observation_Intensity_Adaptation"
cache = Path(os.environ["B"])
tmp = Path(os.environ["W"])
out = root / "results"
cfg = json.loads((root / "configs/protocol.json").read_text())
notice = cfg["notice"]


def load(k):
    return dict(np.load(cache / f"t_{k}.npz"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def basis():
    x = (mlt - 1.5) / 3
    dx = x - np.floor(x)
    i = np.floor(x).astype(int) % 8
    return (
        np.eye(8)[i] * (1 - dx[:, None]) + np.eye(8)[(i + 1) % 8] * dx[:, None]
    ).astype("f")


P = basis()


def sources(data, i):
    r = {"A": data["f"][i]}
    if "h" in data:
        r.update(H=data["h"][i], O=data["o"][i, None])
    return r


def actual(data, i):
    from adapter import final

    ix = data["ok"][:i].sum()
    with np.load(cache / "g_ssusi.npz") as g:
        return {
            m: final(data["y"][i], data["v"][i], data["f"][i], g[m][ix]).reshape(
                -1, 80, 96
            )
            for m in "BDX"
        }


def audit():
    from adapter import P as original
    from heldout import locked

    assert np.array_equal(P, original) and list(seeds) == cfg["seeds"]
    ref = pd.read_csv(prev / "results/summary.csv").set_index(["group", "method"])
    pa = pd.read_csv(prev / "results/paired.csv")
    old = json.loads((prev / "results/experiment.json").read_text())
    assert old["protocol"] == json.loads((prev / "configs/protocol.json").read_text())
    extra = locked("ssusi", True)
    result = {}
    for k, n in cfg["cohorts"].items():
        a = load(k)
        y = a["y"]
        q = a["target"] & b[:, None]
        v = a["v"]
        ok = a["ok"]
        assert y.shape == (n, len(lat), len(mlt)) and a["f"].shape == (n, 5, 80, 96)
        assert (
            not (v & a["target"]).any()
            and np.isfinite(y[q]).all()
            and (y[q] >= 0).all()
        )
        assert len(set(a["t"])) == n and q.sum((1, 2)).min() > 0
        assert np.allclose(a["c"] * 4, np.round(a["c"] * 4))
        if k == "night05":
            u = np.load(cache / "blind.npz")
            assert list(u["seeds"]) == list(seeds) and np.array_equal(
                u["f"].transpose(1, 0, 2, 3), a["f"]
            )
            for name in ["t", "v", "y"]:
                assert np.array_equal(a[name], u[name], equal_nan=True)
        else:
            orig = (
                locked(k)
                if k in ["ssusi", "polar"]
                else {n: z[extra["group"] == k] for n, z in extra.items()}
            )
            for field in ["y", "t", "v", "target", "f", "h", "o", "c"]:
                assert np.array_equal(orig[field], a[field], equal_nan=True), field
        for j in range(n):
            assert not v[j][:, gapcol(a["c"][j])].any()
            assert np.all(np.isin(np.where(q[j])[1], gapcol(a["c"][j])))
        guard = np.isfinite(y) & ~(a["target"] | v)
        assert not guard.any() or k == "polar"
        assert (
            ok.sum() == old["checks"][k]["common"]
            and q[ok].sum() == old["checks"][k]["support"]
        )
        rm = {}
        for i in range(n):
            methods = sources(a, i)
            if k == "ssusi" and ok[i]:
                methods.update(actual(a, i))
            for m, z in methods.items():
                assert np.isfinite(z).all() and z.min() >= 0
                if m != "O":
                    assert (z[:, v[i]] == y[i][v[i]]).all()
                e = z[:, q[i]].astype(float) - y[i][q[i]]
                rm.setdefault(m, []).append(np.sqrt(np.mean(e**2, 1)).mean())
        base = {}
        for m, r in rm.items():
            for scope, vals in (
                [(k, r)] if m in "BDX" else [("all_" + k, r), (k, np.array(r)[ok])]
            ):
                assert np.isclose(ref.loc[(scope, m), "rmse"], np.mean(vals), atol=2e-6)
                base[scope + "_" + m] = round(np.mean(vals), 7)
        if k == "ssusi":
            row = pa.query("group=='ssusi' and pair=='D-B' and metric=='rmse'").iloc[0]
            assert abs(base["ssusi_D"] - base["ssusi_B"] - row.delta) < 1e-6
        print(
            k,
            n,
            len(set(a["t"] // 86400)),
            q.sum(),
            (y[q] == 0).sum(),
            guard.sum(),
            ok.sum(),
            base,
            flush=True,
        )
        result[k] = dict(hash=sha(cache / f"t_{k}.npz"), ref=base)
    (tmp / "checks.json").write_text(json.dumps(result))


if __name__ == "__main__":
    audit()
