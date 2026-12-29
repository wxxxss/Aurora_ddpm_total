"""Check original paired errors, locked arrays and the previous O0 baseline before contrasts."""

from common import (
    A,
    B,
    C,
    F,
    Path,
    b,
    mlt,
    lat,
    check,
    read,
    tag,
    seeds,
    digest,
    modes,
    years,
    utc,
    gapcol,
)
from inputs import load, cache, tmp
import os, json
import numpy as np
from measure_oracle import center, centres, structure, eligible_profiles
from metrics import arr

root = Path(__file__).resolve().parents[1]
cfg = read(root / "configs/protocol.json")
work = Path(os.environ["Z"])
main = ["polar", "ssusi"]


def prior(k, m):
    return np.stack(
        [np.load(C / k / (tag(m, s) + ".npz"))["prior"][4:] for s in seeds], 1
    )


def audit():
    from heldout import locked
    from extensions import central, driver
    from train import load_file, PROTOCOL

    assert seeds == cfg["seeds"]
    old = read(tmp / "checks.json")
    info = {}
    for k in main:
        rows, a = check(k)
        raw = read(F / "code/records" / f"{k}_errors.json")
        assert raw["seeds"] == 5
        for j, m in enumerate(modes):
            y = a["truth"][4:]
            mask = np.isfinite(y) & ~a["known"][4:] & b[None, :, None]
            for i, key in enumerate(["prior", "observed"]):
                pred = np.stack(
                    [np.load(C / k / (tag(m, s) + ".npz"))[key][4:] for s in seeds]
                )
                err = np.where(mask, pred - y, np.nan).astype(float)
                pair = [
                    np.nanmean(abs(err), (-2, -1)).mean(),
                    np.sqrt(np.nanmean(err**2, (-2, -1))).mean(),
                ]
                assert np.allclose(pair, np.array(raw["mean"])[:, j, i], atol=1e-7)
            print(
                k, m, np.array(raw["mean"])[:, j, :], np.array(raw["change_pct"])[:, j]
            )
            ref = read(C / k / (m + ".json"))
            path = A / f"{years[k]}_{m}/best.pt"
            st = load_file(path)
            assert (
                digest(path) == ref["sha256"]
                and st["norm"] == read(A / f"cache/{years[k]}.json")["norm"]
            )
            assert (st["mode"], st["year"], st["protocol"], st["epoch"]) == (
                m,
                years[k],
                PROTOCOL,
                69,
            )
            assert (
                np.isfinite(a["wind"]).all()
                and [ref[t] for t in ("steps", "j", "r")] == cfg["sampling"]
            )
            info[k + m] = ref["sha256"]
            del st
        if k == "ssusi":
            for extra in [False, True]:
                ids, u = central(extra)
                orig = np.load(B / "ssusi_extra.npz") if extra else a
                assert np.array_equal(u["wind"], orig["wind"])
                print("central changes", extra, len(ids), len(u["wind"]))
                if extra:
                    for r, w, o in zip(
                        read(B / "ssusi_extra.json"), u["wind"], u["ref"]
                    ):
                        x, z = driver(r["t"])
                        assert np.array_equal(w, z) and np.array_equal(o, x)
        locked_data = locked(k)
        d = load(k)
        for n in ("y", "v", "t", "c", "f", "h", "o", "target"):
            assert np.array_equal(locked_data[n], d[n], equal_nan=True)
        stats = []
        for i, y in enumerate(d["y"].astype(float)):
            q = d["target"][i] & b[:, None]
            o = d["o"][i]
            assert np.array_equal(o[q], np.where(d["v"][i], y, o)[q])
            fs = [d["f"][i], d["h"][i], o[None]]
            valid = eligible_profiles(y, q, np.concatenate(fs))

            def base(z):
                x = structure(y, z.astype(float), q, d["c"][i], valid, True)
                return [
                    np.sqrt(np.mean((z[q] - y[q]) ** 2)),
                    centres(y, z, q, d["c"][i])["center"],
                    x["w1"],
                ]

            stats.append([np.mean([base(u) for u in f], 0) for f in fs])
        ref = np.mean(stats, 0)
        print("baseline U C O", k, ref)
        assert np.allclose(
            ref[:, 0],
            [2.0054, 2.2118, 2.4994] if k == "polar" else [1.1036, 1.1455, 1.1762],
            atol=0.0001,
        )
        if k == "polar":
            assert np.allclose(ref[:, 1], [1.8280, 1.6358, 1.8365], atol=0.0001)
        else:
            assert np.allclose(
                ref[[0, 2], 1:], [[1.9829, 2.4377], [2.5259, 2.8903]], atol=0.0001
            )
    extra = locked("ssusi", True)
    for k in cfg["groups"]:
        d = load(k)
        assert digest(cache / f"t_{k}.npz") == old[k]["hash"]
        if k not in main + ["night05"]:
            for n in ("y", "v", "t", "c", "f", "h", "o", "target"):
                assert np.array_equal(
                    extra[n][extra["group"] == k], d[n], equal_nan=True
                )
        if k == "night05":
            with np.load(cache / "blind.npz") as z:
                assert (
                    z["sha"] == info["ssusiunconditional"] and list(z["seeds"]) == seeds
                )
                assert np.array_equal(z["f"].transpose(1, 0, 2, 3), d["f"])
                assert (
                    np.array_equal(z["v"], d["v"]) and not d["v"][:, :, gapcol(0)].any()
                )
        assert not (d["v"] & d["target"]).any()
        print(
            k,
            len(d["y"]),
            len(set(d["t"] // 86400)),
            (d["target"] & b[None, :, None]).sum(),
        )
    assert info == cfg["model_sha256"]
    (work / "verified.json").write_text(json.dumps(info))


if __name__ == "__main__":
    audit()
