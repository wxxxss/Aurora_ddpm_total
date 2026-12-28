"""Inventory support without using flux values to choose new masks or splits."""

from observations import *
from collections import Counter

cfg = read(root / "configs/protocol.json")
mc = cfg["mask"]


def percent(x):
    return np.percentile(x, [10, 25, 50, 75, 90], axis=0)


def flux(y, cap):
    s = y[np.isfinite(y)]
    peak = np.nanmax(y.reshape(len(y), -1), 1)
    return dict(
        n=len(s),
        mean=s.mean(),
        zero=(s == 0).mean(),
        gt=[(s > i).mean() for i in (1, 2, 5, 10, 20, cap)],
        p=np.percentile(s, [50, 90, 95, 99]),
        coverage=percent(np.isfinite(y).reshape(len(y), -1).mean(1)),
        peak=percent(peak[np.isfinite(peak)]),
        max=s.max(),
    )


def intervals(d, valid):
    return [int(valid.sum()), len(set(d[valid]))]


def matrix(z, d, high, tm, polar, eligible):
    # Rows are input, columns are removal targets. Remove all latitudes in the target.
    x = np.isfinite(z)
    cnt = x.reshape(len(z), 80, 8, 12).sum((1, 3))
    n = x[:, b].reshape(len(z), 40, 8, 12).sum((1, 3))
    rem = np.tile(n[:, :, None], (1, 1, 8))
    extra = np.zeros_like(n)
    if polar:
        for j in range(8):
            for i in [(12 * j - 1) % 96, (12 * j + 12) % 96]:
                rem[:, i // 12, j] -= x[:, b, i].sum(1)
                extra[:, j] += x[:, :, i].sum(1)
    times = np.nanmedian(tm[:, b].reshape(len(z), 40, 8, 12), axis=(1, 3)) / 60
    ans = {}
    for pct in (10, 20, 30):
        ok = n >= 4.8 * pct
        joint = ok[:, :, None] & ok[:, None, :]
        enough = (cnt.sum(1)[:, None] - cnt - extra >= mc["min_input"]) & (n >= mc["min_target"])
        sup = (rem >= 4.8 * pct) & (ok & enough)[:, None, :] & ~np.eye(8, dtype=bool)

        def tab(arr):
            return dict(n=arr.sum(0), dates=np.sum([arr[d == i].any(0) for i in np.unique(d)], 0))

        ans[str(pct)] = dict(
            joint=tab(joint), support=tab(sup), available=tab(sup & eligible[:, None, None])
        )
        if pct != 20:
            continue
        ans["high"] = [intervals(d, a) for a in (ok & high).T]

        def relation(mask, dtm, strong):
            return dict(
                total=intervals(d, mask),
                strong=intervals(d, mask & strong),
                available=intervals(d, mask & eligible),
                by_minutes=[
                    intervals(d, mask & (dtm >= l) & (dtm < h))
                    for l, h in zip([0, 5, 10, 20, 30], [5, 10, 20, 30, 100])
                ],
            )

        for lag in range(1, 5):
            cols = (np.arange(8) + lag) % 8
            mask = sup[:, np.arange(8), cols] | sup[:, cols, np.arange(8)]
            ans[str(lag) + "h3"] = intervals(d, mask.any(1))
        for key, i, j in [
            ("dawn_night", 1, 7),
            ("day_night", 3, 7),
            ("night_day", 7, 3),
            ("dusk_dawn", 5, 1),
        ]:
            a = [i, (i + 1) % 8]
            p = [j, (j + 1) % 8]
            mask = (n[:, a].sum(1) >= 192) & (n[:, p].sum(1) >= 192)
            delay = abs(np.nanmedian(times[:, a], 1) - np.nanmedian(times[:, p], 1))
            good = mask & (
                cnt.sum(1) - cnt[:, p].sum(1) - (extra[:, p].sum(1) if polar else 0)
                >= mc["min_input"]
            )
            ans[key] = dict(joint=intervals(d, mask), **relation(good, delay, high[:, p].any(1)))
    return ans


def sector(y):
    return y[:, b].reshape(len(y), 40, 8, 12)


def protection(year):
    k = "polar" if year == 1997 else "ssusi"
    rr = [r for r in read(C / k / "cases.json") if r["kind"] != "ovation"]
    if k == "ssusi":
        rr += read(B / "ssusi_extra.json")
    ts = [r["t"] for r in rr if utc(r["t"]).year == year]
    days = set(int(t // 86400) for t in ts)
    base = int(np.datetime64(str(year), "D").astype(int))
    near = set(a + i for a in days for i in (-1, 0, 1))
    disturbed = np.where(np.array(K[str(year)]) > 12)[0]
    for cluster in np.split(disturbed, np.where(np.diff(disturbed) > 16)[0] + 1):
        if len(cluster):
            event = set(range(base + cluster.min() // 8 - 1, base + cluster.max() // 8 + 2))
            if event & near:
                near.update(event)
    return [len(ts), len(set(ts)), len(days), len(near)], near, base


def options(x, polar):
    full = x.sum((1, 2))[:, None]
    col = x.sum(1)
    count = x[:, b].sum(1)

    def rolling(z, n, offset):
        y = np.c_[np.zeros(len(z)), np.tile(z, (1, 2))].cumsum(1)
        return np.roll(y[:, n : n + 96] - y[:, :96], offset, 1)

    return {
        w: (rolling(count, w * 4, 0) >= mc["min_target"])
        & (full - rolling(col, w * 4 + 2 * polar, polar) >= mc["min_input"])
        for w in mc["width"]
    }


def stats(t, y, k):
    d = t // 86400
    return dict(
        n=len(t),
        dates=len(set(d)),
        first=str(utc(t.min()).date()),
        last=str(utc(t.max()).date()),
        kp=[k.min(), k.max()],
        groups=[intervals(d, q) for q in [k <= 3, (k > 3) & (k <= 5), k > 5]],
        cov=percent(np.isfinite(y[:, b]).mean((1, 2))),
        high5=intervals(d, (y[:, b] >= 5).any((1, 2))),
        high10=intervals(d, (y[:, b] >= 10).any((1, 2))),
    )


def inventory(year):
    raw = dict(np.load(cache / f"s{year}.npz"))
    wind = dict(np.load(cache / f"w{year}.npz"))
    polar = year == 1997
    t = raw["t"]
    ix = np.arange(len(t))
    if not polar:
        counts = np.isfinite(raw["y"][:, b]).sum((1, 2))
        ix = np.array(
            [
                max(g, key=lambda i: (counts[i], raw["names"][i]))
                for g in np.split(ix, np.where(np.diff(t) >= 3600)[0] + 1)
            ]
        )
    y = raw["y"][ix]
    t = t[ix]
    d = (t // 86400).astype(int)
    tm = np.zeros_like(y) if polar else raw["tm"][ix]
    w = {k: v[ix] for k, v in wind.items()}
    k = w["kp"]
    cap = np.expm1(read(A / f"cache/{1997 if polar else 2006}.json")["norm"]["aurora"]["range"])
    valid = np.isfinite(y)
    opts = options(valid, int(polar))
    feasible = np.any([v.any(1) for v in opts.values()], 0)
    prot, near, start = protection(year)
    free = w["valid"] & feasible & ~np.isin(d, list(near)) & (year == 2006)
    phase = (d - start) % 30
    val = free & (phase >= 16) & (phase <= 21)
    train = free & ((phase < 15) | (phase > 22))
    # Quarantine an entire disturbance if it spans a split.
    active = np.where(np.array(K[str(year)]) > 12)[0]
    for g in np.split(active, np.where(np.diff(active) > 16)[0] + 1):
        if not len(g):
            continue
        q = (d >= start + g.min() // 8 - 1) & (d <= start + g.max() // 8 + 1)
        if np.any(q & val):
            train[q] = False
    assert not np.any(np.isin(d[train], np.unique(d[val])[:, None] + np.arange(-1, 2)))
    print(year, prot, len(d), w["valid"].sum(), train.sum(), val.sum(), flush=True)
    save = dict(
        total=int(raw["total"]),
        qc_files=len(raw["t"]),
        protection=prot,
        **stats(t, y, k),
        daily=percent(list(Counter(d).values())),
        seconds=percent(np.diff(t)),
        near=w["near"].sum(),
        current=np.isfinite(w["w"][:, 0]).sum(),
        future=(w["near"] & w["future"]).sum(),
        history=w["valid"].sum(),
        full=w["full"].sum(),
        omni_missing=read(cache / f"hro{year}.json")["missing"],
        all=flux(y, cap),
        band=flux(y[:, b], cap),
        sectors=[flux(z, cap) for z in sector(y).transpose(2, 0, 1, 3)],
        coverage=sector(valid).mean((0, 1, 3)),
        geometry=intervals(d, feasible),
        with_history=intervals(d, feasible & w["valid"]),
        width_success=[v.any(1).mean() for v in opts.values()],
        width_starts=[v.mean() for v in opts.values()],
        cap=cap,
    )
    if not polar:
        save["span"] = percent(raw["stats"][ix])
    for key, q in [("train", train), ("val", val)]:
        if q.any():
            save[key] = stats(t[q], y[q], k[q])
    if year != 2005:
        save["matrix"] = matrix(y, d, (sector(y) >= 5).any((1, 3)), tm, polar, train)
        np.save(cache / f"map{year}.npy", valid.mean(0))
    np.savez(cache / f"split{year}.npz", ix=ix, train=train, val=val)
    write(cache / f"inventory{year}.json", save)


if __name__ == "__main__":
    for year in (1997, 2006, 2005):
        inventory(year)
