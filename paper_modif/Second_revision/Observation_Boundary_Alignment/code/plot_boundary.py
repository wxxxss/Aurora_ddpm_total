"""Four figures at 600 dpi. Flux maps share a physical colour scale across methods."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, ListedColormap
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd
from boundary_data import root, work, cfg, np, lat, mlt, b, ll, tt, utc, cycle
from score_boundary import outputs, profile_series, geometry

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.linewidth": 0.7,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
        "legend.frameon": False,
    }
)
grey = "#E4E7EA"
gold = "#F4CF80"
rose = "#E58DA7"
colors = {
    "M0": "#373D49",
    "B2": "#335D36",
    "M1rest": "#AA4F29",
    "M2": "#98732D",
    "M3": "#508AA2",
    "S1": "#0078A7",
    "S2": "#008477",
    "S3": "#212E80",
    "S4": "#667147",
    "O3": "#8B629D",
    "O": "#777777",
}
theta = (np.arange(97) - 0.5) * np.pi / 48
radius = np.maximum(
    0,
    90
    - np.linspace(lat[0] - (lat[1] - lat[0]) / 2, lat[-1] + (lat[1] - lat[0]) / 2, 81),
)
norm = PowerNorm(0.5, 0, 32, clip=True)
cmap = plt.get_cmap("viridis")
letters = "abcdefghijk"


def map_panel(ax, z, observed=None, mask=None, overlap=None, c=np.nan, show_mlt=False):
    ax.set_theta_zero_location("S")
    ax.set_facecolor(grey)
    ax.grid(False)
    ax.pcolormesh(
        theta, radius, z, norm=norm, cmap=cmap, shading="flat", rasterized=True
    )
    if mask is not None:
        ax.pcolormesh(
            theta,
            radius,
            np.where(mask, 1, np.nan),
            cmap=ListedColormap([gold]),
            shading="flat",
        )
    if overlap is not None:
        ax.pcolormesh(
            theta,
            radius,
            np.where(overlap, 1, np.nan),
            cmap=ListedColormap([rose]),
            shading="flat",
        )
    if observed is not None and 0 < observed.sum() < observed.size:
        m = np.c_[observed, observed[:, 0]]
        th, r = np.meshgrid(np.r_[mlt, 24] * np.pi / 12, 90 - lat)
        ax.contour(th, r, m.astype(float), [0.5], colors=["#f3f8ff"], linewidths=0.45)
    if np.isfinite(c):
        for h in [c - 4 - 0.125, c + 4 - 0.125]:
            ax.plot([h * np.pi / 12] * 2, [0, 40], color="black", lw=0.55, ls="--")
    ax.set_ylim(0, 40)
    ax.set_xticks(np.arange(4) * np.pi / 2, labels=[])
    ax.set_yticks([10, 20, 30], labels=[])
    ax.grid(color="#F7FAFF", alpha=0.5, lw=0.45)
    ax.spines["polar"].set_linewidth(0.55)
    if show_mlt:
        for angle, label in zip(np.arange(4) * np.pi / 2, ("00", "06", "12", "18")):
            ax.text(
                angle,
                32,
                label,
                fontsize=6.5,
                ha="center",
                va="center",
                bbox=dict(
                    facecolor="white", edgecolor="none", boxstyle="round,pad=0.13"
                ),
            )


def title(f, name):
    f.text(0.5, 0.975, name, va="top", ha="center", weight="bold", fontsize=15)


def colorbar(f, y):
    bar = f.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=f.add_axes([0.24, y, 0.51, 0.016]),
        orientation="horizontal",
        ticks=[0, 1, 5, 12, 20, 32],
        extend="max",
    )
    bar.ax.set_xlabel("Energy flux (erg cm⁻² s⁻¹)", labelpad=2)


def close(f, n):
    f.savefig(root / f"figures/Figure_{n}.png", dpi=600)
    plt.close(f)


def natural(sat, n):
    cols = ["Observed", "O", "M0", "M1raw", "M1rest", "M3", "S1", "S2", "S3"]
    titles = [
        "Observed",
        "OVATION fill",
        "Current DDPM",
        "Historical\nthreshold",
        "Threshold +\nrestore",
        "Overlap\nsampling",
        "Centre",
        "Centre +\nwidth",
        "Centre, width\n+ direction",
    ]
    f = plt.figure(figsize=(14, 7.4))
    grid = f.add_gridspec(
        4,
        len(cols),
        left=0.069,
        right=0.984,
        bottom=0.135,
        top=0.846,
        wspace=0.17,
        hspace=0.26,
    )
    title(
        f,
        ("Polar/UVI" if sat == "polar" else "F16/SSUSI")
        + " reconstruction and boundary continuity",
    )
    for row, (i, label) in enumerate([(1, "U"), (1, "C"), (2, "U"), (2, "C")]):
        d, p, v3, _, _, _ = outputs(sat, "main", label, 8711, i)
        y, v = d["y"][i], d["v"][i]
        p["Observed"] = y
        for j, m in enumerate(cols):
            ax = f.add_subplot(grid[row, j], projection="polar")
            map_panel(ax, p[m], v if m in ("M0", "S3") else None, show_mlt=j == 0)
            if row == 0:
                ax.set_title(titles[j], fontsize=9, pad=13, weight="bold")
            if j == 0:
                bb = grid[row, j].get_position(f)
                f.text(0.013, bb.y1 - 0.009, letters[row], weight="bold", fontsize=12)
                f.text(
                    0.029,
                    (bb.y0 + bb.y1) / 2,
                    f"{str(utc(d['t'][i]))[:19]}  |  {label}",
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=7.2,
                )
    colorbar(f, 0.067)
    f.text(
        0.5,
        0.11,
        "Seed 8711   •   UTC   •   U unconditional   •   C solar-wind conditioned   •   White line marks retained coverage",
        ha="center",
        fontsize=8.4,
    )
    close(f, n)


def controlled():
    f = plt.figure(figsize=(14, 7.4))
    title(f, "Boundary alignment under controlled masking")
    cols = ["Truth", "Masked", "M0", "M3", "S1", "S2", "S3"]
    labels = [
        "Observed truth",
        "Input and overlap",
        "Current DDPM",
        "Overlap DDPM",
        "Centre",
        "Centre + width",
        "Full alignment",
    ]
    grid = f.add_gridspec(
        3,
        8,
        width_ratios=[1] * 7 + [2.2],
        left=0.067,
        right=0.98,
        top=0.855,
        bottom=0.17,
        wspace=0.24,
        hspace=0.46,
    )
    examples = [
        ("polar", "main", "C"),
        ("ssusi", "main", "U"),
        ("ssusi", "irregular", "U"),
    ]
    for row, (sat, kind, label) in enumerate(examples):
        from score_boundary import batch

        d, _ = batch(sat, kind)
        i = 0 if kind == "irregular" else cfg["illustration_rows"]["controlled"][sat]
        d, z, v3, _, _, _ = outputs(sat, kind, label, 8711, i)
        y, v, q, c = [d[n][i] for n in ["y", "v", "q", "c"]]
        z["Truth"] = y
        z["Masked"] = np.where(v3, y, np.nan)
        for j, m in enumerate(cols):
            ax = f.add_subplot(grid[row, j], projection="polar")
            img = z[m] if m in ("Truth", "Masked") else np.where(v | q, z[m], np.nan)
            map_panel(
                ax,
                img,
                v if m in ("M0", "S3") else None,
                q if m == "Masked" else None,
                v & ~v3 if m == "Masked" else None,
                c,
                show_mlt=j == 0,
            )
            if row == 0:
                ax.set_title(labels[j], fontsize=9, pad=14, weight="bold")
            if j == 0:
                bb = grid[row, j].get_position(f)
                f.text(0.014, bb.y1, letters[row], weight="bold", fontsize=12)
                lab = (
                    ("Polar" if sat == "polar" else "SSUSI")
                    + "  "
                    + label
                    + "  "
                    + ("8 h gap" if kind == "main" else "Irregular")
                )
                f.text(
                    0.032,
                    (bb.y0 + bb.y1) / 2,
                    lab,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=8,
                )
        ax = f.add_subplot(grid[row, 7])
        r = grid[row, 7].get_position(f)
        ax.set_position([r.x0 + 0.026, r.y0, r.width - 0.026, r.height])
        if kind == "main":
            h = cycle(mlt - c)
            take = (h >= -5.5) & (h <= 5.5)
            order = np.flatnonzero(take)[np.argsort(h[take])]
            ax.axvspan(-4.125, 3.875, color="#f9f0dd")
            ax.set_xlabel("MLT from gap centre (h)")
        else:
            h = mlt
            order = np.arange(len(h))
            ax.set_xlabel("MLT (h)")
        for m in ["Truth", "M0", "M3", "S3"]:
            p = profile_series(z[m], (q | v) & b[:, None])[0]
            ax.plot(
                h[order],
                p[order],
                color="black" if m == "Truth" else colors[m],
                lw=1.3,
                ls="--" if m == "M3" else "-",
                label=m,
            )
        ax.set_ylabel("Centre MLAT (°)")
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="y", color="#e2e4e7", lw=0.5)
    f.legend(
        handles=[
            Patch(fc=gold, label="Withheld truth"),
            Patch(fc=rose, label="Overlap"),
            Patch(fc=grey, label="No support"),
        ]
        + [
            Line2D([], [], label=k, color="black" if k == "Truth" else colors[k])
            for k in ["Truth", "M0", "M3", "S3"]
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.124),
        ncol=7,
        fontsize=8,
    )
    colorbar(f, 0.062)
    close(f, 3)


def quantitative():
    f, aa = plt.subplots(2, 3, figsize=(12, 7.9))
    title(f, "Quantitative evaluation of structural continuity")
    f.subplots_adjust(
        left=0.079, right=0.978, top=0.828, bottom=0.135, wspace=0.32, hspace=0.60
    )
    pair = (
        pd.read_pickle(work / "paired.pkl")
        .query("kind=='main' and baseline=='M0'")
        .set_index(["sat", "model", "method", "metric"])
    )
    methods = ["M1rest", "M2", "M3", "S1", "S2", "S3", "O3", "B2"]
    metrics = [
        ("centre05", "Boundary centre MAE", "Reduction (°)"),
        ("slope", "Boundary direction", "Slope error reduction (° h⁻¹)"),
        ("width", "Boundary width MAE", "Reduction (°)"),
        ("gradient", "Cross-boundary flux gradients", "Reduction (flux per degree)"),
        ("rmse", "Entire gap flux RMSE", "Reduction (erg cm⁻² s⁻¹)"),
        ("core", "Gap-core centre MAE", "Reduction (°)"),
    ]
    groups = [("polar", "C"), ("ssusi", "U"), ("polar", "U"), ("ssusi", "C")]
    for i, (a, (h, label, unit)) in enumerate(zip(aa.flat, metrics)):
        a.set_title(label, loc="left", weight="bold")
        a.text(
            -0.14, 1.06, letters[i], transform=a.transAxes, weight="bold", fontsize=12
        )
        a.axhline(0, lw=0.7, color="#373D49")
        a.grid(axis="y", color="#e0e4e8", lw=0.5)
        a.set_axisbelow(True)
        for j, method in enumerate(methods):
            for gi, (sat, m) in enumerate(groups):
                idx = (sat, m, method, h)
                if idx not in pair.index:
                    continue
                r = pair.loc[idx]
                x = j + (gi - 1.5) * 0.16
                color = colors[method]
                a.vlines(x, r.lo, r.hi, lw=1.0, color=color)
                a.plot(
                    x,
                    r.gain,
                    "o" if sat == "polar" else "s",
                    ms=4.6,
                    mfc=color if gi < 2 else "white",
                    mec=color,
                )
        a.set_ylabel(unit)
        a.set_xticks(
            range(len(methods)), ["M1", "M2", "M3", "S1", "S2", "S3", "O3", "B2"]
        )
        a.yaxis.set_major_locator(MaxNLocator(5))
    handles = [
        Line2D(
            [],
            [],
            color="#404650",
            ls="",
            marker="o" if s == "polar" else "s",
            mfc="#404650" if j < 2 else "white",
            label=s.title() + " " + m,
        )
        for j, (s, m) in enumerate(groups)
    ]
    f.legend(handles=handles, loc="center", bbox_to_anchor=(0.50, 0.906), ncol=4)
    f.text(
        0.5,
        0.037,
        "Reduction versus M0   •   95% UTC-date cluster intervals   •   M1 restores observations   •   O3 aligned OVATION   •   B2 local transition",
        ha="center",
        fontsize=8.8,
    )
    close(f, 4)


if __name__ == "__main__":
    natural("polar", 1)
    natural("ssusi", 2)
    controlled()
    quantitative()
