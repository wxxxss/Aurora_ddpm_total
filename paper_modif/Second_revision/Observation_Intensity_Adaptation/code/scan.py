"""Inventory direct F16 observations. Persist signed seconds relative to the orbital median."""

from extensions import *
from multiprocessing import Pool

cache = Path(os.environ["B"])


def orbit(path):
    sec = (
        dt.datetime.strptime(re.search(r"20\d{5}T\d{6}", path.name)[0], "%Y%jT%H%M%S")
        - dt.datetime(1970, 1, 1)
    ).total_seconds()
    with nc.Dataset(path) as f:
        f.set_auto_mask(False)
        ut = f["UT_N"][:].astype(float)
        valid = (ut > 0) & (ut <= 24)
        if valid.sum() < 2000:
            return
        rel = (ut[valid] * 3600 - sec + 43200) % 86400 - 43200
        delta = np.median(rel)
        if not -60 < delta < 6300:
            return
        take = np.abs(rel - delta) <= 1800
        valid[valid] = take
        la, lt, v = [
            f[k][:][valid]
            for k in ["LATITUDE_GEOMAGNETIC_GRID_MAP", "MLT_GRID_MAP", "ENERGY_FLUX_NORTH_MAP"]
        ]
        ok = (
            (la >= 50)
            & (la <= 90)
            & (lt >= 0)
            & (lt <= 24)
            & np.isfinite(v)
            & (v >= 0)
            & (v < 1e20)
        )
        bins = (
            np.rint((la[ok] - 50) * 79 / 40).astype(int) * 96
            + np.floor(lt[ok] * 4 + 0.5).astype(int) % 96
        )
        cnt = np.bincount(bins, minlength=7680)
        y = np.bincount(bins, weights=v[ok], minlength=7680) / np.maximum(cnt, 1)
        y[cnt == 0] = np.nan
        if not cnt.any():
            return
        offsets = (rel - delta)[take][ok]
        tm = np.bincount(bins, weights=offsets, minlength=7680) / np.maximum(cnt, 1)
        tm[cnt == 0] = np.nan
        return (
            sec + delta,
            y.reshape(80, 96).astype("f"),
            tm.reshape(80, 96).astype("f"),
            [np.ptp(rel), np.ptp(offsets), len(rel) - take.sum()],
        )


def run(year, pool):
    paths = sorted((f16 / str(year)).glob("*/*aurora*.nc"))
    items = []
    for i, x in enumerate(pool.imap(orbit, paths, chunksize=4)):
        if x is not None and utc(x[0]).year == year:
            items.append((*x, paths[i].name))
        if i % 500 == 0:
            print(year, i, len(items))
    t, y, tm, stats, names = zip(*sorted(items, key=lambda a: a[0]))
    print(
        year,
        len(paths),
        len(items),
        len(set(t)),
        len(set(n.split("REV")[-1][:5] for n in names)),
        np.nanmax(y),
    )
    np.savez(cache / f"s{year}.npz", total=len(paths), t=t, y=y, tm=tm, stats=stats, names=names)


if __name__ == "__main__":
    with Pool(12) as pool:
        for year in (2006, 2005):
            run(year, pool)
