"""Sample changed masks with the archived annual models and matched random streams."""

import sys
import torch
from train import device, load_file, build_model, seed_all, PROTOCOL
from boundary_data import (
    A,
    C,
    read,
    seeds,
    cfg,
    work,
    years,
    digest,
    cached,
    variants,
    cases,
    irregular,
    np,
    os,
)


@torch.no_grad()
def run(label, sat):
    mode = {"U": "unconditional", "C": "conditional"}[label]
    dev = device(os.environ.get("DEVICE", "npu:0"))
    path = A / f"{years[sat]}_{mode}/best.pt"
    ref = read(C / sat / (mode + ".json"))
    assert digest(path) == ref["sha256"] and ref["input"] == digest(
        C / sat / "input.npz"
    )
    state = load_file(path)
    norm = state["norm"]
    assert norm == read(A / f"cache/{years[sat]}.json")["norm"]
    assert (state["year"], state["mode"], state["epoch"], state["protocol"]) == (
        years[sat],
        mode,
        69,
        PROTOCOL,
    )
    net = build_model(mode, dev)
    net.load_state_dict(state["model_state_dict"])
    net.eval().requires_grad_(False)
    del state
    fmt = lambda x: torch.tensor(x, device=dev, dtype=torch.float32)
    a = norm["aurora"]
    w = norm["omni"]
    for kind, d in [("main", cases(sat)), ("irregular", irregular(sat))]:
        arms = variants(sat, d, kind == "irregular")
        prior = cached(sat, mode) if kind == "main" else None
        wind = fmt((d["wind"] - w["min"]) / w["range"]) if label == "C" else None

        def draw(v, seed, y=d["y"]):
            yy = np.where(v, y, 0)
            x = fmt(((np.log1p(yy) - a["min"]) / a["range"])[:, None])
            seed_all(seed, dev)
            out = net.sample(
                x, fmt(v[:, None]), wind, num_inference_steps=120, j=10, r=3
            )
            z = np.expm1(out[:, 0].cpu().numpy() * a["range"] + a["min"])
            assert np.isfinite(z).all() and z.min() >= 0
            z[v] = yy[v]
            return z

        if prior is not None:
            repl = draw(d["v"], seeds[0], np.where(d["q"], 12345, d["y"]))
            ix = np.r_[1:3, 4:34]
            diff = np.max(abs(repl[ix] - prior[0, ix]))
            print(sat, label, "base replay max", diff, flush=True)
            assert diff < 5e-5
        for seed_index, seed in enumerate(seeds):
            done = []
            for m, v in arms.items():
                if seed_index and m in ["M3short", "M3long"]:
                    continue
                p = work / f"{sat}_{kind}_{label}_{m}_{seed}.npy"
                if kind == "main" and np.array_equal(v, d["v"]):
                    continue
                twin = next((n for n in done if np.array_equal(v, arms[n])), None)
                if twin is not None:
                    continue
                if not p.exists():
                    arr = draw(v, seed)
                    temp = p.with_suffix(".tmp")
                    with temp.open("wb") as f:
                        np.save(f, arr)
                    temp.replace(p)
                print(sat, label, kind, seed, m, flush=True)
                done.append(m)
    print(sat, label, "complete", flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
