"""Frozen-model paired replay, missing extension priors and single-seed latitude shuffle."""

import sys, torch
from train import device, load_file, build_model, seed_all
from validate import (
    A,
    B,
    C,
    work,
    main,
    cache,
    load,
    np,
    os,
    cfg,
    read,
    seeds,
    digest,
    years,
    modes,
    prior,
)
from extensions import central
from common import guard, check


def shuffle(y, v):
    rng = np.random.default_rng(28672)
    z = np.zeros_like(y)
    for a, h, b in zip(y, v, z):
        for j in range(a.shape[1]):
            b[h[:, j], j] = rng.permutation(a[h[:, j], j])
            assert np.array_equal(np.sort(a[h[:, j], j]), np.sort(b[h[:, j], j]))
    return z


@torch.no_grad()
def run(label):
    dev = device(os.getenv("DEVICE", "npu:0"))
    m = modes[int(label == "U")]
    for k in main:
        path = A / f"{years[k]}_{m}/best.pt"
        assert digest(path) == read(work / "verified.json")[k + m]
        state = load_file(path)
        norm = state["norm"]
        z = norm["aurora"]
        w = norm["omni"]
        net = build_model(m, dev)
        net.load_state_dict(state["model_state_dict"])
        net.eval().requires_grad_(False)
        del state

        def tensor(x):
            return torch.tensor(x, dtype=torch.float32, device=dev)

        def draw(y, v, wind, seed):
            x = tensor(((np.log1p(np.nan_to_num(y)) - z["min"]) / z["range"])[:, None])
            mask = tensor(v[:, None])
            cond = tensor((wind - w["min"]) / w["range"]) if label == "C" else None
            seed_all(seed, dev)
            a = (
                net.sample(x, mask, cond, num_inference_steps=120, j=10, r=3)
                .cpu()
                .numpy()[:, 0]
            )
            a = np.expm1(a * z["range"] + z["min"])
            assert np.isfinite(a).all() and a.min() >= 0
            a[v] = y[v]
            return a

        def compare(x, y):
            print("max replay deviation", np.max(abs(x - y)), flush=True)
            assert np.allclose(x, y, atol=5e-5, rtol=1e-5)

        seed = seeds[0]
        rows, original = check(k)
        a = central(False)[1] if k == "ssusi" else original
        v = a["known"].copy() if k == "ssusi" else guard(a["known"], rows)
        y = a["truth"]
        wind = a["wind"]
        v[:4] = False
        print(k, m, "prior with constant input, observed replay")
        compare(
            draw(np.ones_like(y), np.zeros_like(v), wind, seed)[4:], prior(k, m)[:, 0]
        )
        field = "f" if label == "U" else "h"
        compare(draw(y, v, wind, seed)[4:], load(k)[field][:, 0])
        p = work / f"{k}_{label}s.npy"
        if not p.exists():
            np.save(p, draw(shuffle(y, v), v, wind, seed)[4:])
        if k == "polar":
            continue
        for name in ["extra"] + (["night05"] if label == "U" else []):
            if name == "extra":
                ids, u = central(True)
                y, v, wind = u["truth"], u["known"], u["wind"]
                a = np.load(B / f"ssusi_extra_{m}_{seed}.npy")
                a[ids] = np.load(B / f"ssusi_central_ext_{m}_{seed}.npy")[ids]
            else:
                d = load(name)
                y, v, wind = d["y"], d["v"], None
                a = d["f"][:, 0]
                with np.load(cache / "strong.npz") as extra:
                    if not extra["reused"]:
                        y = np.vstack((y, extra["y"][None]))
                        v = np.vstack((v, np.isfinite(extra["y"])[None]))
            print(name, len(y), "observed replay")
            compare(draw(y, v, wind, seed)[: len(a)], a)
            for s in seeds:
                p = work / f"{name}_{label}0_{s}.npy"
                if not p.exists():
                    np.save(
                        p, draw(np.zeros_like(y), np.zeros_like(v), wind, s)[: len(a)]
                    )
                print(name, s, flush=True)
        del net


if __name__ == "__main__":
    run(sys.argv[1])
