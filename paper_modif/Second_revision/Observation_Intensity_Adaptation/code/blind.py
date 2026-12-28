"""New geometry-only, night-centred cross-year stress test. No training or selection on flux."""

from frozen import *


def select():
    year = 2005
    z = dict(np.load(cache / "s2005.npz"))
    w = dict(np.load(cache / "w2005.npz"))
    ix = np.load(cache / "split2005.npz")["ix"]
    _, near, _ = protection(year)
    t = z["t"]
    days = t // 86400
    v = np.isfinite(z["y"][:, b])
    good = (v[:, :, (mlt >= 9) & (mlt < 15)].sum((1, 2)) >= 192) & (
        v[:, :, (mlt >= 21) | (mlt < 3)].sum((1, 2)) >= 192
    )
    chosen = []
    val = np.sort(ticks[np.load(A / "cache/val_2006.npy")])
    for month in range(1, 13):
        for half in (0, 1):
            for i in ix:
                when = utc(t[i])
                if (
                    when.month != month
                    or int(when.day > 15) != half
                    or not good[i]
                    or not w["valid"][i]
                    or days[i] in near
                ):
                    continue
                if np.min(abs(t[i] - val)) < 3600:
                    continue
                chosen.append(i)
                near.update([days[i] + s for s in (-1, 0, 1)])
                break
    print("night blind cases", len(chosen), [str(utc(t[i]))[:10] for i in chosen])
    y = z["y"][chosen]
    return dict(ix=chosen, t=t[chosen], y=y, v=np.isfinite(y) & ~gap(0), w=w["w"][chosen])


@torch.no_grad()
def main():
    sample = select()
    a = read(C / "ssusi/cases.json")[2]
    i = np.argmin(abs(np.load(cache / "s2006.npz")["t"] - a["t"]))
    y = np.load(cache / "s2006.npz")["y"][i]
    wind = np.load(cache / "w2006.npz")["w"][i]
    same = np.array_equal(np.load(C / "ssusi/input.npz")["truth"][2], y, equal_nan=True)
    print("strong unchanged", same, wind)
    yy = sample["y"]
    v = sample["v"]
    if not same:
        yy = np.concatenate([yy, y[None]])
        v = np.concatenate([v, np.isfinite(y)[None]])
    dev = device("npu:0")
    path = A / "2006_unconditional/best.pt"
    assert digest(path) == cfg["ddpm"]["sha2006"]
    st = load_file(path)
    z = st["norm"]["aurora"]
    model = build_model("unconditional", dev)
    model.load_state_dict(st["model_state_dict"])
    model.eval().requires_grad_(False)
    h = fingerprint(model)
    pred = []
    img = []

    def tensor(x):
        return torch.tensor(x, dtype=torch.float32, device=dev)

    for seed in seeds:
        seed_all(seed, dev)
        u = (
            model.sample(
                tensor(neutral(yy, v, z)),
                tensor(v[:, None]),
                None,
                num_inference_steps=120,
                j=10,
                r=3,
            )
            .cpu()
            .numpy()[:, 0]
        )
        f = np.expm1(u * z["range"] + z["min"])
        f[v] = yy[v]
        assert np.isfinite(f).all() and f.min() >= 0
        pred.append(f[: len(sample["ix"])])
        img.append(
            np.load(C / "ssusi" / (tag("unconditional", seed) + ".npz"))["observed"][2]
            if same
            else f[-1]
        )
        print(seed)
    assert fingerprint(model) == h and digest(path) == cfg["ddpm"]["sha2006"]
    np.savez(cache / "blind.npz", **sample, f=pred, seeds=seeds, sha=cfg["ddpm"]["sha2006"])
    np.savez(cache / "strong.npz", y=y, w=wind, f=img, ix=i, reused=same)


if __name__ == "__main__":
    main()
