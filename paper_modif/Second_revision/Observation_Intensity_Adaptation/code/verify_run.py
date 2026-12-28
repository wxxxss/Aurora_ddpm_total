"""Cross-check model versions, support and figures. Export aggregates only."""

from statistics_oi import *
from PIL import Image


def verify():
    report = {}
    summary = pd.read_csv(out / "summary.csv")
    pairs = pd.read_csv(out / "paired.csv")
    table = stack("metrics")
    p = cache / "masked.npz"
    raw = dict(np.load(p))
    assert digest(p) == read(cache / "freeze_even.json")["sig"]
    for k, year in years.items():
        for m in modes:
            sha = digest(A / f"{year}_{m}/best.pt")
            assert sha == read(C / k / (m + ".json"))["sha256"]
            if m == "unconditional":
                assert sha == cfg["ddpm"][f"sha{year}"]
            report[f"{year}_{m}"] = sha
    for name, info in fit["log"].items():
        assert digest(cache / f"models/{name}.pt") == info["sha"]
    for key in groups:
        data = dict(np.load(cache / f"t_{key}.npz"))
        y = data["y"]
        v = data["v"]
        h = data["target"]
        obs = np.isfinite(y)
        guarded = obs & ~(h | v)
        assert not (h & v).any() and not ((v | h) & ~obs).any()
        if key != "polar":
            assert not guarded.any()
        t = data["t"]
        ok = data["ok"]
        assert (
            min(abs(np.floor(t[:, None] / 86400) - np.floor(raw["t"][None] / 86400)).ravel()) >= 2
        )
        if key != "polar":
            g = np.load(cache / f"g_{key}.npz")
            for perm in ("perm_E", "perm_M"):
                dest = g[perm]
                assert len(np.unique(dest, axis=0)) == 30 and np.all(
                    np.sort(dest, axis=1) == np.arange(ok.sum())
                )
                assert np.min(abs(t[ok][dest] // 86400 - t[ok] // 86400)) >= 2
        sub = table[(table.group == key) & (table.region == "overall") & table.eligible]
        for m, q in sub.groupby("method"):
            a = summary[(summary.group == key) & (summary.method == m)].iloc[0]
            assert (
                a.n == ok.sum()
                and a.npix == h[ok][:, b].sum()
                and np.isclose(q.rmse.mean(), a.rmse)
            )
            assert np.allclose(q["npix"].values, h[ok][:, b].sum((1, 2)))
        assert np.allclose(data["f"].transpose(1, 0, 2, 3)[:, v], y[v])
        report[key] = dict(
            total=len(y),
            common=int(ok.sum()),
            dates=len(set(t[ok] // 86400)),
            kp=[min(map(kp, t[ok])), max(map(kp, t[ok]))],
            high=int((y[ok][:, b][h[ok][:, b]] >= 5).sum()),
            support=int(h[ok][:, b].sum()),
            guard=int(guarded.sum()),
            coverage=percent(obs[ok][:, b].mean((1, 2))),
        )
    for _, r in pairs.iterrows():
        assert abs(r.delta - (r.new - r.base)) < 2e-5 and r.wins <= r.n and r.dates <= r.n
    assert len(list((root / "figures").glob("*.png"))) == 6
    for j in range(1, 7):
        with Image.open(root / f"figures/Figure_{j}.png") as img:
            assert min(img.info["dpi"]) >= 300
            img.verify()
    a = np.load(cache / "strong.npz")
    v = np.isfinite(a["y"])
    mask = ~v & b[:, None] & ((mlt >= 21) | (mlt < 3))
    g = np.load(cache / "g_strong.npz")
    strong = dict(measured=int(v.sum()), night_missing=int(mask.sum()), A=a["f"][:, mask].mean())
    for m in g:
        strong[m] = final(a["y"], v, a["f"], g[m][0])[..., mask].mean()
    inv = {}
    for year in (1997, 2006, 2005):
        z = read(cache / f"inventory{year}.json")
        z["daily_counts"] = dict(
            Counter(
                map(
                    str,
                    Counter(
                        (
                            np.load(cache / f"s{year}.npz")["t"][
                                np.load(cache / f"split{year}.npz")["ix"]
                            ]
                            // 86400
                        ).astype(int)
                    ).values(),
                )
            )
        )
        inv[str(year)] = z
    run = dict(
        protocol=cfg,
        fields=fields(),
        inventory=inv,
        fit=fit,
        checks=report,
        split=read(cache / "selection.json"),
        strong_example=strong,
        archive={p.name: len(list(p.glob("*/*aurora*.nc"))) for p in sorted(f16.glob("20??"))},
    )
    write(out / "experiment.json", run)
    print("checks passed", strong)


if __name__ == "__main__":
    verify()
