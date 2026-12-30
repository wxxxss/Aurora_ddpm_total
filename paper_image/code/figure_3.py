"""Draw manuscript Figure 3 from the two archived Figure 7 OVATION fields.

Run python paper_image/code/figure_3.py with the paper_image caches, the
annual archive and the local Natural Earth assets configured for catalog.py.
The projection and layer styling follow the Natural Earth version of earth.data.
"""
import datetime as dt
import json

import aacgmv2
import cartopy.crs as ccrs
from cartopy.feature.nightshade import Nightshade
import numpy as np
from scipy import ndimage as nd

from art import colors, inputs, label, panel, periodic, plt, scale, unit
from catalog import A, D, F, lat, match, mlt, ov, sw, ticks, utc
from earth import green

DPI = 600
SIZE = (9.4, 6.15)
WIDTH = .47
N = round(DPI * SIZE[0] * WIDTH)
PROJ = ccrs.Orthographic(110., 90.)
EXTENT = (*PROJ.x_limits, *PROJ.y_limits)
# Polar exposure midpoint UTC, instantaneous HRO2 UTC, Bz, speed, pressure
CASES = [
    ("1997-03-19 11:03:22.200", "1997-03-19 11:05:00", -2.47, 320.9, 1.77),
    ("1997-01-28 18:14:44.200", "1997-01-28 18:15:00", -3.52, 665.1, 2.73),
]


def check_source(index, field):
    """Trace the physical reference back to the time-stamped production chunk."""
    run = json.loads((A / "cache/1997.json").read_text())["run"]
    folder = D / "ovation_data/1996_2016/continuous" / run
    with np.load(folder / "00000000.npz") as first:
        policy = json.loads(first["meta"].item())["policy"]
    start = dt.datetime.fromisoformat(policy["start"].replace("Z", "+00:00"))
    offset, rem = divmod(int(ticks[index]) - int(start.timestamp()), 300)
    if rem or policy["minutes"] != 5 or policy["driver"] != "instantaneous":
        raise ValueError("Unexpected OVATION time grid")
    chunk, row = divmod(offset, policy["chunk"])
    with np.load(folder / f"{chunk * policy['chunk']:08d}.npz") as data:
        meta = json.loads(data["meta"].item())
        rec = meta["rows"][row]
        if (meta["run"] != run or not rec["valid"]
                or set(rec["components"]) != {"diff", "mono"}
                or rec["driver"]["ticks"] != [int(ticks[index])]):
            raise ValueError("OVATION source mismatch")
        np.testing.assert_array_equal(rec["driver"]["solar"][0], sw[index])
        np.testing.assert_allclose(data["mlat"], lat)
        np.testing.assert_allclose(data["mlt"], mlt)
        raw = data["flux"][row]
        np.testing.assert_array_equal(np.log1p(raw), ov[index])
        np.testing.assert_allclose(field, raw, rtol=3e-7)


def cases():
    rows, arrays = inputs("polar")
    for stamp, driver, bz, speed, pressure in CASES:
        time = dt.datetime.fromisoformat(stamp)
        ix, = [k for k, r in enumerate(rows) if utc(r["t"]) == time]
        r = rows[ix]
        index = match(r["t"])
        if (index != r["id"] or utc(ticks[index]) != dt.datetime.fromisoformat(driver)
                or r["driver_utc"] != driver):
            raise ValueError(f"Unexpected driver time for {stamp}")
        np.testing.assert_array_equal(r["wind"], sw[index])
        np.testing.assert_allclose(sw[index, 2:], [bz, speed, pressure], atol=5e-5)
        field = arrays["ref"][ix]
        np.testing.assert_array_equal(field, np.expm1(ov[index]))
        if field.shape != (80, 96) or not np.isfinite(field).all() or field.min() < 0:
            raise ValueError("Expected complete physical electron energy flux")
        check_source(index, field)
        print(stamp, driver, sw[index], field.min(), field.max(), flush=True)
        yield time, float(sw[index, 3]), field


def magnetic_grid(time):
    """Interpolate transverse components to avoid a discontinuity at 00 MLT."""
    phi, lam = np.meshgrid(np.linspace(30, 90, 181),
                           np.linspace(-180, 180, 541), indexing="ij")
    ml, lon, _ = aacgmv2.convert_latlon_arr(
        phi.ravel(), lam.ravel(), np.full(phi.size, 120.), time, method_code="G2A")
    angle = (lon / 15 + aacgmv2.convert_mlt(0, time)[0]) * np.pi / 12
    return [((90 - ml) * f(angle)).reshape(phi.shape) for f in (np.cos, np.sin)]


def planet(data, norm):
    """Sample the original basemap and both flux grids at final print resolution."""
    raster = plt.imread(D / "background_img/natural-earth-1_large2048px.png")
    base = np.zeros((N, N, 3), dtype=np.uint8)
    overlays = [np.zeros((N, N, 4), dtype=np.uint8) for _ in data]
    grids = [magnetic_grid(time) for time, _, _ in data]
    geo = ccrs.PlateCarree()
    x = (np.arange(N) + .5) * np.ptp(PROJ.x_limits) / N + PROJ.x_limits[0]
    # Work in strips to bound memory without reducing projection resolution.
    for start in range(0, N, 128):
        s = slice(start, start + 128)
        xx, yy = np.meshgrid(x, x[::-1][s])
        lon, la = geo.transform_points(PROJ, xx, yy).transpose(2, 0, 1)[:2]
        inside = np.isfinite(la)
        lon, la = np.nan_to_num(lon), np.nan_to_num(la)
        uv = [(90 - la) * raster.shape[0] / 180 - .5,
              (lon + 180) * raster.shape[1] / 360 - .5]
        for k in range(3):
            channel = nd.map_coordinates(raster[..., k], uv, order=1, mode="nearest")
            base[s, :, k] = np.rint(255 * channel * inside)
        coords = [(la - 30) * 3, (lon + 180) * 1.5]
        for grid, (_, _, field), overlay in zip(grids, data, overlays):
            X, Y = [nd.map_coordinates(a, coords, order=1, mode="nearest") for a in grid]
            i = (40 - np.hypot(X, Y)) * 79 / 40
            i = np.where((la > 30) & np.isfinite(i), i, -10)
            j = np.nan_to_num(np.arctan2(Y, X) * 48 / np.pi) % 96
            v, valid = periodic(field, i, j)
            overlay[s] = green(norm(v), bytes=True)
            overlay[s, :, 3] = np.rint(255 * np.clip((v - .055) / .18, 0, 1) * valid)
    return base, overlays


def main():
    data = list(cases())
    norm = colors.PowerNorm(gamma=.55, vmin=0, vmax=9)
    base, overlays = planet(data, norm)
    fig = plt.figure(figsize=SIZE, dpi=DPI, facecolor="black")
    for k, (time, speed, _) in enumerate(data):
        x = .015 + .5 * k
        center = x + WIDTH / 2
        label(fig, center, .968, f"({'ab'[k]})  OVATION Prime", 14, True, "white")
        label(fig, center, .925, rf"$V_{{\mathrm{{sw}}}}$ = {speed:.0f} km s$^{{-1}}$",
              11, False, "white")
        ax = panel(fig, x, .185, WIDTH, WIDTH * SIZE[0] / SIZE[1], projection=PROJ)
        ax.set_global()
        ax.set_facecolor("black")
        ax.imshow(base, origin="upper", extent=EXTENT, transform=PROJ, zorder=0)
        ax.gridlines(linestyle="dashed", alpha=.3, color="white")
        ax.coastlines("50m", color="white", alpha=.5, linewidth=.5)
        ax.add_feature(Nightshade(time, alpha=.4))
        ax.imshow(overlays[k], origin="upper", extent=EXTENT, transform=PROJ,
                  zorder=3, interpolation="antialiased")
        ax.set_axis_off()
        label(fig, center, .158, time.strftime("%d %b %Y   ·   %H:%M:%S UTC"),
              10, False, "#c9dbe8")
    scale(fig, [.226, .104, .548, .018], green, norm, [0, 1, 2, 3, 5, 7, 9],
          "Electron energy flux  (" + unit + ")", "white", "max")
    fig.savefig(F / "data_image/Figure_3.png", dpi=DPI, facecolor="black",
                transparent=False, pil_kwargs={"compress_level": 9})
    plt.close(fig)


if __name__ == "__main__":
    main()
