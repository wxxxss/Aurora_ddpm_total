"""Reproduce Polar support and construct trailing complete-bin OMNI features."""

from scan import *
import aurora_v3.io as io
from aurora_v3.scripts.generate_ovation import newell
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)
root = Path(__file__).resolve().parents[1]
out = root / "results"
io.GENERATION = frozenset(range(1995, 2017))


def polar_products():
    data = []
    count = 0
    for path in sorted((R / "data/polar/processed_aacgm").glob("*1997*80x96.npz")):
        z = dict(np.load(path))
        n = z["n_obs"]
        e = z["energy_flux"]
        assert np.array_equal(n > 0, z["valid_mask"]) and np.array_equal(np.isfinite(e), n > 0)
        assert np.allclose(z["mlt"] * 4 % 1, 0.5) and np.array_equal(
            np.rint((z["mlat"] - 50) * 79 / 40), np.arange(80)
        )
        t = z["time_utc"].astype("int64") / 1000
        count += len(t)
        for j in np.where((z["quality"] == 0) & (z["coverage"] > 0.12))[0]:
            w = n[j].astype(float)

            def remap(x):
                return x + np.roll(x, 1, axis=1)

            y = remap(np.nan_to_num(e[j]) * w) / np.maximum(remap(w), 1)
            y[(w == 0) | (np.roll(w, 1, axis=1) == 0)] = np.nan
            data.append((t[j], y.astype("f"), path.name + "#" + str(j)))
    t, y, names = zip(*data)
    np.savez(cache / "s1997.npz", t=t, y=y, names=names, total=count)


def wind(year):
    a = np.load(cache / f"s{year}.npz")
    t = a["t"]
    base = int(np.datetime64(str(year), "s").astype(int))
    tt = np.arange(base - 7200, base + 365 * 86400 + 300, 300)
    x, h = io.drivers(Path(os.environ["OMNI_HRO2_5MIN"]), tt, io.SOLAR)
    z = np.c_[x, newell(x)]
    z[~np.isfinite(z).all(1)] = np.nan
    last = (t.astype(int) - tt[0]) // 300 - 1
    assert np.all(tt[last] + 300 <= t)
    past = z[last[:, None] - np.arange(24)]
    counts = np.isfinite(past[:, :, 0])
    hist = np.c_[past[:, 0], np.nanmean(past[:, :6], 1), np.nanmean(past, 1)]
    hist[counts[:, :6].sum(1) < 5, 6:12] = np.nan
    hist[counts.sum(1) < 20, 12:] = np.nan
    nearest = np.rint((t - tt[0]) / 300).astype(int)
    active = np.array([kp(v) for v in t])
    valid = np.isfinite(hist).all(1)
    print(
        year,
        int(a["total"]),
        len(t),
        len(set(t)),
        len(set(t // 86400)),
        np.isfinite(z[nearest, 0]).sum(),
        valid.sum(),
        np.nanmin(a["y"]),
        np.nanmax(a["y"]),
    )
    write(
        cache / f"hro{year}.json",
        dict(
            sources=h,
            missing=np.isnan(x[24:-1]).mean(0),
            complete=np.isfinite(z[24:-1, 0]).mean(),
        ),
    )
    np.savez(
        cache / f"w{year}.npz",
        w=hist,
        valid=valid,
        full=counts.all(1),
        kp=active,
        tick=tt[last],
        near=np.isfinite(z[nearest, 0]),
        future=tt[nearest] > t,
    )


if __name__ == "__main__":
    polar_products()
    for y in (1997, 2006, 2005):
        wind(y)
