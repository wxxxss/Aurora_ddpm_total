"""Render four publication figures using precomputed date-clustered intervals."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import PowerNorm, ListedColormap
from matplotlib.ticker import MaxNLocator
from string import ascii_lowercase
import numpy as np
import pandas as pd
from validate import cfg, work, root, main, load, utc, lat, mlt
from evaluate import setup

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#59606a",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.frameon": False,
        "axes.labelpad": 5,
        "axes.titlepad": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "lines.linewidth": 1.6,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    }
)
names = ["Polar", "SSUSI"]
colors = {
    "O": "#656977",
    "U0": "#729BBF",
    "U": "#005B90",
    "C0": "#DCA46B",
    "C": "#BD4A10",
    "Y": "#161616",
}
methods = list(colors)[:5]
labels = ["OVATION", "U0   No obs.", "U   With obs.", "C0   No obs.", "C   With obs."]


def read(n):
    return pd.read_pickle(work / (n + ".pkl"))


S = (
    read("summary")
    .query("mode=='seed' and scope=='all'")
    .set_index(["group", "method", "metric"])
)
P = read("paired").query("mode=='seed'").set_index(["group", "pair", "metric"])
D = read("distance").set_index(["group", "pair", "metric", "scope"])
A = read("decomposition").set_index(["group", "model", "metric"])


def save(f, n):
    f.savefig(root / f"figures/Figure_{n}.png", dpi=600)
    plt.close(f)


def style(ax, i, title, y=None):
    ax.set_title(title, loc="left")
    ax.text(
        -0.135,
        1.045,
        ascii_lowercase[i],
        fontsize=12,
        weight="bold",
        transform=ax.transAxes,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.55, color="#e3e6ea")
    if y:
        ax.set_ylabel(y)
    ax.yaxis.set_major_locator(MaxNLocator(5))


def point(ax, x, s, c, marker="o", gain=False, mult=1):
    v = (s.gain if gain else s.value) * mult
    ax.vlines(x, s.lo * mult, s.hi * mult, color=c, lw=1.35)
    ax.plot(x, v, marker=marker, ms=5.7, mec="white", mew=0.55, color=c, ls="none")


def key(f, y, cols, items):
    f.legend(
        [a for a, b in items],
        [b for a, b in items],
        loc="center",
        bbox_to_anchor=(0.51, y),
        ncol=cols,
        fontsize=8.5,
        columnspacing=2,
        handletextpad=0.6,
    )


def methodkey(f, y):
    key(f, y, 5, [(Patch(fc=colors[m]), l) for m, l in zip(methods, labels)])


def heading(f, name):
    f.text(0.5, 0.976, name, va="top", ha="center", weight="bold", size=14)


def zero(a):
    a.axhline(0, lw=0.85, color="#42474d", zorder=1)


def fig1():
    f, ax = plt.subplots(2, 2, figsize=(9.6, 6.65))
    f.subplots_adjust(
        left=0.087, right=0.978, wspace=0.27, top=0.81, bottom=0.117, hspace=0.57
    )
    heading(f, "Contribution of observations to auroral reconstruction")
    methodkey(f, 0.898)
    for i, k in enumerate(main):
        a = ax[0, i]
        style(a, i, names[i], "Error (°)")
        for j, m in enumerate(methods):
            for t, h in enumerate(["center", "w1"]):
                point(a, t + (j - 2) * 0.14, S.loc[k, m, h], colors[m])
        a.set(
            xticks=[0, 1],
            xticklabels=["Centre MAE", "Wasserstein distance"],
            ylim=(0.6, 3.55),
            xlim=(-0.5, 1.5),
        )
    a = ax[1, 0]
    style(a, 2, "Gain from observations", "Error reduction (°)")
    zero(a)
    for i, k in enumerate(main):
        for j, m in enumerate("UC"):
            for l, h in enumerate(cfg["primary"]):
                point(
                    a,
                    l + (2 * i + j - 1.5) * 0.17,
                    P.loc[k, m + "-" + m + "0", h],
                    colors[m],
                    ["o", "s"][i],
                    True,
                )
    a.set(
        xticks=range(4),
        xticklabels=["Centre", "Wasserstein", "Demeaned\nRMSE", "Adjacent\nchange"],
        xlim=(-0.55, 3.55),
        ylim=(-0.13, 1.02),
    )
    a.legend(
        handles=[
            Line2D([], [], marker=s, color="#40444d", ms=5, ls="", label=n)
            for s, n in zip("os", names)
        ],
        ncol=2,
        loc="upper right",
        handlelength=1,
    )
    a = ax[1, 1]
    style(a, 3, "Centre MAE relative to OVATION", "Error reduction (°)")
    zero(a)
    for i, k in enumerate(main):
        for j, m in enumerate("UC"):
            row = A.loc[k, m, "center"]
            x = i * 2 + j
            a.bar(x - 0.16, row.prior_difference, 0.30, color=colors[m + "0"])
            a.bar(x + 0.16, row.observation_gain, 0.30, color=colors[m])
            a.scatter(
                x,
                row.total_gain,
                s=27,
                marker="D",
                ec="white",
                lw=0.55,
                color="#12161c",
                zorder=3,
            )
    a.set(
        xticks=range(4),
        xticklabels=["Polar U", "Polar C", "SSUSI U", "SSUSI C"],
        ylim=(-0.45, 0.88),
    )
    a.legend(
        handles=[
            Patch(fc="#bcc2ce", label="Prior"),
            Patch(fc="#4b5160", label="Observation"),
            Line2D([], [], marker="D", ls="", color="#12161c", ms=4, label="Total"),
        ],
        loc="upper left",
        ncol=3,
        handlelength=1,
        columnspacing=1,
        fontsize=8,
    )
    f.text(
        0.5,
        0.025,
        "Case means and 95% date-cluster intervals     •     Positive reduction indicates improvement",
        ha="center",
        fontsize=8,
    )
    save(f, 1)


def fig2():
    f, axes = plt.subplots(2, 3, figsize=(10.2, 6.55))
    f.subplots_adjust(
        left=0.074, right=0.98, wspace=0.38, top=0.815, bottom=0.133, hspace=0.53
    )
    heading(f, "Recovery of auroral position and longitudinal variation")
    methodkey(f, 0.90)
    for i, (h, title, unit) in enumerate(
        [
            ("position", "Mean absolute offset", "Latitude (°)"),
            ("anomaly", "Demeaned trajectory", "RMSE (°)"),
            ("trend", "Adjacent change", "MAE (° per 0.5 h)"),
            ("cr", "Trajectory correlation", "Pearson r"),
        ]
    ):
        a = axes.flat[i]
        style(a, i, title, unit)
        for j, k in enumerate(main):
            for l, m in enumerate(methods):
                point(a, j + 0.15 * (l - 2), S.loc[k, m, h], colors[m])
        a.set(xticks=[0, 1], xticklabels=names, xlim=(-0.48, 1.48))
        a.margins(y=0.14)
    a = axes.flat[4]
    style(a, 4, "Trajectory MSE reduction", "Reduction (°²)")
    for i, k in enumerate(main):
        for j, m in enumerate("UC"):
            r = A.loc[k, m, "mse"]
            x = i * 2 + j
            a.bar(x, r.position_gain, 0.64, color=colors[m])
            a.bar(x, r.shape_gain, 0.64, bottom=r.position_gain, color=colors[m + "0"])
    a.set(
        xticks=range(4),
        xticklabels=["Polar\nU", "Polar\nC", "SSUSI\nU", "SSUSI\nC"],
        ylim=(0, 4.9),
    )
    a.legend(
        handles=[
            Patch(fc="#4b5160", label="Offset"),
            Patch(fc="#bcc2ce", label="Shape"),
        ],
        ncol=2,
        handlelength=1,
        columnspacing=1,
        loc="upper left",
    )
    a = axes.flat[5]
    style(a, 5, "Closer to observed centre", "Improved bins (%)")
    a.axhline(50, ls="--", color="#666666", lw=0.85)
    for i, k in enumerate(main):
        for j, m in enumerate("UC"):
            point(a, i + (j - 0.5) * 0.24, S.loc[k, m, "closer"], colors[m], mult=100)
    a.set(xticks=[0, 1], xticklabels=names, xlim=(-0.55, 1.55), ylim=(35, 82))
    f.text(
        0.5,
        0.024,
        "95% date-cluster intervals     •     Polar n = 30 (correlation n = 29)     •     SSUSI n = 30",
        ha="center",
        fontsize=8,
    )
    save(f, 2)


def fig3():
    f, axes = plt.subplots(3, 2, figsize=(9.65, 8.7))
    heading(f, "Spatial reach of observational constraints")
    f.subplots_adjust(
        left=0.094, right=0.98, wspace=0.28, top=0.861, bottom=0.122, hspace=0.72
    )
    pairs = cfg["contrasts"]
    key(
        f,
        0.919,
        4,
        [
            (
                Line2D(
                    [],
                    [],
                    ls="",
                    marker="o" if j < 2 else "D",
                    color=colors[p[0]],
                    mfc=colors[p[0]] if j < 2 else "white",
                    ms=5,
                ),
                p.replace("-", " vs "),
            )
            for j, p in enumerate(pairs)
        ],
    )
    for i, k in enumerate(main):
        for j, (h, title) in enumerate(
            [
                ("center", "Centre MAE"),
                ("w1", "Wasserstein distance"),
                ("trend", "Adjacent change"),
            ]
        ):
            a = axes[j, i]
            style(a, j * 2 + i, names[i] + "   /   " + title, "Error reduction (°)")
            zero(a)
            labels = []
            regions = (
                ["r" + str(t) for t in range(6)]
                if j < 2
                else ["edge", "middle", "core"]
            )
            hours = ["0–0.5", "0.5–1", "1–2", "2–3", "3–4", ">4"]
            for l, g in enumerate(regions):
                name = hours[l] if j < 2 else g.title()
                if (k, pairs[0], h, g) not in D.index:
                    labels.append(name + "\nn = 0")
                    continue
                for m, p in enumerate(pairs):
                    r = D.loc[k, p, h, g]
                    x = l + (m - 1.5) * (0.15 if j < 2 else 0.115)
                    color = colors[p[0]]
                    a.vlines(x, r.lo, r.hi, color=color, lw=1.1)
                    a.plot(
                        x,
                        r.gain,
                        marker="o" if m < 2 else "D",
                        markersize=4.4,
                        color=color,
                        mfc=color if m < 2 else "white",
                        mew=0.95,
                        ls="none",
                    )
                labels.append(name + f"\nn = {int(r.n)}")
            a.set(
                xticks=range(len(regions)),
                xticklabels=labels,
                xlim=(-0.55, len(regions) - 0.45),
            )
            a.margins(y=0.10)
            a.set_xlabel(
                "Nearest retained MLT column (h)"
                if j < 2
                else "Position in the 8 h gap"
            )
    f.text(
        0.5,
        0.022,
        "Positive reduction indicates improvement     •     95% date-cluster intervals     •     n = paired cases",
        ha="center",
        fontsize=8,
    )
    save(f, 3)


def fig4():
    f = plt.figure(figsize=(13.4, 7.55))
    heading(f, "Representative reconstructions and auroral trajectories")
    grid = f.add_gridspec(
        3,
        6,
        width_ratios=[1] * 5 + [2.15],
        left=0.029,
        right=0.982,
        top=0.836,
        bottom=0.167,
        wspace=0.23,
        hspace=0.48,
    )
    cm = plt.get_cmap("viridis")
    norm = PowerNorm(0.5, 0, 32, clip=True)
    grey = "#e0e4e9"
    hidden = "#ffd899"
    for j, (k, time) in enumerate(zip(["polar", "ssusi", "high"], cfg["examples"])):
        d = load(k)
        i = next(i for i, t in enumerate(d["t"]) if str(utc(t))[:19] == time)
        y, v, c, q, flds, t, p, bins, *_ = setup(k, i, "seed")
        # Hide guard cells in the masked panel and show them separately.
        w = d["target"][i]
        guard = np.isfinite(y) & ~(v | w)
        images = [y, np.where(v, y, np.nan)] + [
            np.where(w, flds[m][0], np.where(v, y, np.nan)) for m in ("O", "U0", "U")
        ]
        theta = np.arange(97) * 2 * np.pi / 96 - np.pi / 96
        radius = 90 - np.linspace(
            lat[0] - (lat[1] - lat[0]) / 2, lat[-1] + (lat[1] - lat[0]) / 2, 81
        )
        radius[-1] = 0
        x = c + np.arange(16) * 0.5 - 3.875
        for l, z in enumerate(images):
            a = f.add_subplot(grid[j, l], projection="polar")
            a.set_theta_zero_location("S")
            a.set_facecolor(grey)
            a.grid(False)
            a.pcolormesh(theta, radius, z, cmap=cm, norm=norm, shading="flat")
            for mask, color in [(w, hidden), (guard, "#ED8BA7")]:
                if (l == 1 or l > 1 and mask is guard) and mask.any():
                    a.pcolormesh(
                        theta,
                        radius,
                        np.where(mask, 1, np.nan),
                        cmap=ListedColormap([color]),
                        shading="flat",
                    )
            a.set_ylim(0, 40)
            a.set_xticks(np.arange(4) * np.pi / 2, labels=["00", "06", "12", "18"])
            a.tick_params(axis="x", pad=-2, labelsize=6.7)
            a.set_yticks([10, 20, 30], labels=[])
            a.grid(color="white", alpha=0.6, lw=0.44)
            a.spines["polar"].set_linewidth(0.55)
            for edge in (c - 4 - 0.125, c + 4 - 0.125):
                a.plot(
                    [edge * np.pi / 12] * 2, [0, 40], lw=0.85, ls="--", color="black"
                )
            if l != 1:
                line = t if l == 0 else p[["O", "U0", "U"][l - 2]][0]
                for color, lw in [("black", 1.65), ("white", 0.95)]:
                    a.plot(
                        x * np.pi / 12,
                        90 - np.where(bins, line, np.nan),
                        lw=lw,
                        color=color,
                    )
            if j == 0:
                a.set_title(
                    [
                        "Observed",
                        "Masked input",
                        "Direct OVATION",
                        "Without obs.  U0",
                        "With obs.  U",
                    ][l],
                    pad=17,
                    fontsize=9,
                )
            if l == 0:
                row = a.get_position().y1
                title = ["Polar", "SSUSI", "SSUSI  ·  High Kp"][j]
                f.text(0.012, row + 0.015, ascii_lowercase[j], size=12, weight="bold")
                f.text(
                    0.007,
                    row - 0.095,
                    title + "   " + time[0:10] + "   " + time[11:16],
                    rotation=90,
                    size=6.6,
                    ha="center",
                    va="center",
                )
        a = f.add_subplot(grid[j, 5])
        pos = a.get_position()
        a.set_position(
            [pos.x0 + 0.025, pos.y0 + 0.007, pos.width - 0.025, pos.height - 0.014]
        )
        a.axvspan(c - 4, c + 4, color="#fcf5e7")
        a.axvline(c, ls="--", lw=0.85, color="#68605c")
        for m in ["O", "U0", "C0", "C", "U", "Y"]:
            yy = t if m == "Y" else p[m][0]
            a.plot(
                x,
                np.where(bins, yy, np.nan),
                color=colors[m],
                lw=1.6 if m in ("U", "Y") else 1.2,
                ls="--" if m.endswith("0") else "-",
                marker="." if m == "Y" else None,
                ms=4,
            )
        a.set(
            xticks=np.arange(c - 4, c + 5, 2),
            xticklabels=[f"{val%24:g}" for val in np.arange(c - 4, c + 5, 2)],
            xlim=(c - 4, c + 4),
            ylabel="MLAT (°)",
        )
        a.yaxis.set_major_locator(MaxNLocator(4))
        a.grid(axis="y", lw=0.45, color="white")
        if j == 0:
            a.set_title("Auroral centre", pad=22)
        if j == 2:
            a.set_xlabel("MLT (h)")
    key(
        f,
        0.108,
        9,
        [
            (
                Line2D([], [], ls="--" if m.endswith("0") else "-", color=colors[m]),
                "Observed" if m == "Y" else ("OVATION" if m == "O" else m),
            )
            for m in ["Y", "O", "U0", "U", "C0", "C"]
        ]
        + [
            (Patch(fc=hidden), "Withheld"),
            (Patch(fc="#ED8BA7"), "Guard"),
            (Patch(fc=grey), "No data"),
        ],
    )
    bar = f.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cm),
        cax=f.add_axes([0.07, 0.052, 0.39, 0.017]),
        orientation="horizontal",
        ticks=[0, 2, 8, 18, 32],
        extend="max",
    )
    bar.ax.set_xlabel("Energy flux (erg cm⁻² s⁻¹)", labelpad=1.5)
    f.text(
        0.55,
        0.046,
        "Seed 8711   •   UTC   •   8 h gap   •   Retained data outside gap",
        size=8.5,
    )
    f.text(
        0.55,
        0.022,
        "White centre trace   •   Rings at 60°, 70°, 80° MLAT   •   Dashed midline at gap centre",
        size=8,
    )
    save(f, 4)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
