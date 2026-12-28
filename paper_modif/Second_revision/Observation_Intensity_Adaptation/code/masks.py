"""Two geometry-only interventions on each sampled orbit. No dependence on target flux."""

from support import *


def make():
    src = dict(np.load(cache / "s2006.npz"))
    split = dict(np.load(cache / "split2006.npz"))
    w = np.load(cache / "w2006.npz")["w"]
    rng = np.random.default_rng(mc["seed"])
    ix = split["ix"]
    days = src["t"][ix] // 86400
    v = np.isfinite(src["y"][ix])
    opts = options(v, 0)
    records = []
    for part in ["train", "val"]:
        for day in np.unique(days[split[part]]):
            idx = np.flatnonzero((days == day) & split[part])
            for block in np.array_split(idx, min(len(idx), mc["orbits_daily"])):
                j = rng.choice(block)
                i = ix[j]
                obs = v[j]
                tm = src["tm"][i]
                seen = []

                def add(label, h):
                    h = obs & h
                    if h[b].sum() < mc["min_target"] or (obs & ~h).sum() < mc["min_input"]:
                        return False
                    if any(np.array_equal(h, p) for p in seen):
                        return False
                    seen.append(h)
                    records.append((part, i, label, h))
                    return True

                def sector_mask():
                    for width in rng.choice(mc["width"], 5, replace=False, p=mc["ssusi"]):
                        for start in rng.permutation(np.where(opts[width][j])[0]):
                            if add(str(width), (np.arange(96) - start) % 96 < width * 4):
                                return True

                assert sector_mask()
                if rng.random() < 0.4:
                    a, c = np.nanpercentile(tm[b], [33, 67])
                    for key in rng.permutation(["middle", "end", "dawn", "day"]):
                        if key == "middle":
                            ok = add(key, (tm >= a) & (tm <= c))
                        elif key == "end":
                            ok = add(key, tm <= a if rng.random() < 0.5 else tm >= c)
                        elif key == "day":
                            ok = obs[b, :][:, (mlt >= 9) & (mlt < 15)].sum() >= 192 and add(
                                key, (mlt >= 21) | (mlt < 3)
                            )
                        else:
                            ok = False
                            if obs[b][:, (mlt >= 3) & (mlt < 9)].sum() >= 192:
                                for s in rng.permutation([0, 3, 4, 5, 6, 7]):
                                    if add(key, mlt // 3 == s):
                                        ok = True
                                        break
                        if ok:
                            break
                if len(seen) < 2:
                    assert sector_mask()
    part, ix, label, target = map(np.array, zip(*records))
    y = src["y"][ix]
    obs = np.isfinite(y)
    known = obs & ~target
    assert (
        np.isfinite(w[ix]).all()
        and not (known & target).any()
        and np.array_equal(known | target, obs)
    )
    np.savez(
        cache / "masked.npz",
        part=part,
        ix=ix,
        t=src["t"][ix],
        name=src["names"][ix],
        kind=label,
        target=target,
        known=known,
        guard=np.zeros_like(known),
        obs=obs,
        y=y,
        w=w[ix],
    )
    stats_out = {}
    for key in ("train", "val"):
        q = part == key
        z = np.unique(ix[q])
        d = stats(src["t"][z], src["y"][z], np.load(cache / "w2006.npz")["kp"][z])
        d.update(
            masks=int(q.sum()),
            kinds=dict(Counter(label[q])),
            pixels=int(target[q][:, b].sum()),
            high_masks=((y[q][:, b] >= 5) & target[q][:, b]).any((1, 2)).sum(),
            coverage_in=percent(known[q][:, b].mean((1, 2))),
        )
        print(key, d)
        stats_out[key] = d
    write(cache / "selection.json", stats_out)


if __name__ == "__main__":
    make()
