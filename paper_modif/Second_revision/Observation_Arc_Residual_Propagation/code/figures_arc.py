"""Four native grid figures with frozen contacts, display seed and physical colour scale."""

from figures2d import (
    plt,
    bar,
    zoom,
    stamp,
    colors,
    title,
    map_panel,
    Patch,
    Line2D,
    MaxNLocator,
    grey,
    gold,
)
from archive import np, pd, utc, config, root, load, result, out, previous
from score import profiles, methods, xy

colors.update(
    {
        "R1": "#2A79B6",
        "R2": "#008579",
        "R3": "#804BA8",
        "O-R3": "#B93E69",
        "R2-rotated": "#AC766C",
    }
)


def save(f, num):
    f.savefig(root / "figures" / f"Figure_{num}.png", dpi=600)
    plt.close(f)


def tag(ax, h):
    ax.set_title(
        "OVATION" if h == "O" else h,
        color=colors.get(h, "black"),
        fontsize=9.5,
        pad=6,
        weight="bold",
    )


def maps(job):
    y, v, q, c, t, base, params = load(job)
    data, _, _ = pd.read_pickle(result(job))
    m = config["primary"][job[0]]
    return y, v, q, utc(t), methods(base, data, m, 0), params[m, 0], previous(job)[1]


def circle(ax, loc):
    ax.scatter(
        np.arctan2(loc[0], -loc[1]),
        np.linalg.norm(loc) * 180 / (np.pi * 6371),
        s=108,
        facecolors="none",
        edgecolors="#FF8539",
        lw=1.15,
        zorder=6,
    )


def label(f, ax, j, text):
    box = ax.get_position()
    f.text(0.012, box.y1 - 0.003, "abcd"[j], fontsize=12, weight="bold")
    f.text(
        0.043,
        (box.y0 + box.y1) / 2,
        text,
        ha="center",
        va="center",
        fontsize=8.4,
        linespacing=1.45,
    )


def natural(s, num):
    f = plt.figure(figsize=(15.8, 8.8))
    title(
        f,
        (
            "Polar/UVI   |   Observation-guided auroral continuation"
            if s == "polar"
            else "F16/SSUSI   |   Narrow arc and energy-flux continuation"
        ),
    )
    gs = f.add_gridspec(
        4, 8, left=0.09, right=0.988, top=0.89, bottom=0.135, wspace=0.075, hspace=0.18
    )
    for j, i in enumerate(config["figures"]["natural"]):
        y, v, q, t, fields, old, arcs = maps((s, "natural", i))
        loc = (
            (old[0]["start"] + old[0]["generated"]) / 2
            if old
            else xy[arcs[0]["anchor"]]
        )
        for col, h in enumerate(
            ["Observed", "O", "M0", "B2", "R3", "R2", "R1", "O-R3"]
        ):
            z = np.where(v, y, np.nan) if col == 0 else fields[h]
            ax = f.add_subplot(gs[2 * j, col], projection="polar")
            map_panel(ax, z, show_mlt=col == 0)
            if j == 0:
                tag(ax, h)
            if not col:
                circle(ax, loc)
                label(
                    f,
                    ax,
                    2 * j,
                    t.strftime("%d %b %Y\n%H:%M:%S UT")
                    + "\n\n"
                    + ("Conditional" if s == "polar" else "Unconditional"),
                )
            if h in ["R2", "R3", "O-R3"]:
                ref = "O-R1" if h == "O-R3" else "R1"
                if np.array_equal(z, fields[ref]):
                    stamp(ax, "fallback to " + ref)
                elif h == "R3" and np.array_equal(z, fields["R2"]):
                    stamp(ax, "fallback to R2")
            ax = f.add_subplot(gs[2 * j + 1, col])
            zoom(ax, z, loc)
            if not col:
                ax.set_yticks([-500, 0, 500])
                ax.tick_params(axis="y", length=2, labelsize=7, pad=1)
                label(f, ax, 2 * j + 1, "Detail\n(km)")
    bar(f, 0.328, 0.063, 0.353)
    f.legend(
        handles=[
            Patch(fc=grey, label="No observation"),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                mfc="none",
                mec="#FF8539",
                label="Detail centre",
            ),
        ],
        loc="center left",
        ncol=2,
        bbox_to_anchor=(0.018, 0.064),
        fontsize=8,
    )
    f.text(0.835, 0.062, "12 MLT at top    ·    50–90° MLAT", fontsize=8.5, ha="center")
    save(f, num)


def controlled():
    f = plt.figure(figsize=(17, 8.8))
    title(f, "Controlled masking   |   Recovery of intensity and morphology")
    gs = f.add_gridspec(
        4,
        9,
        left=0.083,
        right=0.953,
        top=0.88,
        bottom=0.152,
        wspace=0.13,
        hspace=0.27,
        width_ratios=[1] * 8 + [1.86],
    )
    for j, (s, k) in enumerate(
        [
            ("polar", "main"),
            ("ssusi", "main"),
            ("polar", "irregular"),
            ("ssusi", "irregular"),
        ]
    ):
        i = config["figures"][s if k == "main" else k]
        y, v, q, t, a, _, arcs = maps((s, k, i))
        arc = next(h for h in arcs if h.get("measurable"))
        origin = xy[arc["anchor"]]
        for col, h in enumerate(
            ["Truth", "Masked", "O", "M0", "B2", "R2", "R3", "O-R3"]
        ):
            ax = f.add_subplot(gs[j, col], projection="polar")
            z = y if col < 2 else a[h]
            map_panel(
                ax,
                np.where(v | q, z, np.nan),
                mask=q if col == 1 else None,
                show_mlt=col == 0,
            )
            if not col:
                circle(ax, origin)
                label(
                    f,
                    ax,
                    j,
                    ("Polar C" if s == "polar" else "SSUSI U")
                    + "\n"
                    + ("8 h" if k == "main" else "Irregular")
                    + "\n\n"
                    + t.strftime("%d %b %Y\n%H:%M UT"),
                )
            if j == 0:
                tag(ax, h)
        ax = f.add_subplot(gs[j, -1])
        if j == 0:
            tag(ax, "Hidden transverse profile")
        r = xy - origin
        ids = np.flatnonzero(q.ravel() & (np.linalg.norm(r, axis=1) <= 630))
        x = r[ids] @ arc["normal"] - arc["transverse"][0]
        for h, style in [
            ("Truth", "-"),
            ("M0", "-"),
            ("B2", ":"),
            ("R3", "--"),
            ("O-R3", "-."),
        ]:
            z = y if h == "Truth" else a[h]
            loc, val = profiles(z.reshape(1, -1), ids, x)
            ax.plot(
                loc,
                val[0],
                ls=style,
                marker="o" if h == "Truth" else ".",
                ms=3.2,
                color=colors[h],
                lw=1.5,
                label=h,
            )
        ax.axvline(0, color="#818999", lw=0.55, zorder=0)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.tick_right()
        ax.spines["right"].set_visible(True)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    ax.set_xlabel("Distance from truth centre (km)", fontsize=8)
    f.text(
        0.986,
        0.515,
        "Electron energy flux  (erg cm$^{-2}$ s$^{-1}$)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=9,
    )
    bar(f, 0.34, 0.064, 0.29)
    f.legend(
        handles=[
            Patch(fc=grey, label="Outside V ∪ Q"),
            Patch(fc=gold, label="Withheld Q"),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                mfc="none",
                mec="#FF8539",
                label="Local contact",
            ),
        ],
        loc="center left",
        bbox_to_anchor=(0.013, 0.058),
        ncol=3,
        fontsize=8,
        handlelength=1.2,
    )
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="center right",
        bbox_to_anchor=(0.982, 0.051),
        ncol=5,
        fontsize=8,
        columnspacing=1.2,
    )
    save(f, 3)


def quantitative():
    d = pd.read_pickle(out / "paired.pkl")
    d = d[
        (d.subset == "all")
        & (d.dates >= 10)
        & (d.model == d.sat.map(config["primary"]))
    ]
    tab = d.set_index(["sat", "kind", "method", "ref", "metric"])
    f, axes = plt.subplots(3, 3, figsize=(15.1, 11.5))
    f.subplots_adjust(
        top=0.87, bottom=0.075, left=0.086, right=0.983, wspace=0.39, hspace=0.42
    )
    title(f, "Residual propagation   |   Paired gains and 95% confidence intervals")
    groups = [
        ("polar", "main"),
        ("ssusi", "main"),
        ("polar", "irregular"),
        ("ssusi", "irregular"),
    ]
    names = ["Polar  8 h", "SSUSI  8 h", "Polar  irregular", "SSUSI  irregular"]
    labels = [
        "Profile RMSE",
        "Position (km)",
        "Tangent angle (°)",
        "Width error (km)",
        "Local peak MAE",
        "False signal at zero flux (pp)",
        "Full gap RMSE",
        "R3 gain by distance (km)",
        "DDPM vs OVATION · RMSE gain (%)",
    ]
    series = ["B2", "R1", "R2", "R2-rotated", "R3"]

    def dot(ax, idx, y, h, scale=1, pct=False):
        if idx not in tab.index:
            return
        a = tab.loc[idx]
        v, lo, hi = (a.pct, a.pct_lo, a.pct_hi) if pct else (a.gain, a.lo, a.hi)
        ax.plot(
            [lo * scale, hi * scale],
            [y, y],
            color=colors[h],
            lw=1.35,
            solid_capstyle="round",
        )
        ax.scatter(
            v * scale, y, s=21, color=colors[h], edgecolor="white", lw=0.4, zorder=3
        )

    for j, ax in enumerate(axes.ravel()):
        ax.set_title(
            "abcdefghi"[j] + "    " + labels[j],
            loc="left",
            fontsize=10.5,
            pad=9,
            weight="bold",
        )
        ax.grid(axis="x", alpha=0.19)
        ax.axvline(0, ls="--", color="#626B77", lw=0.8)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        rows = groups
        if j == 5:
            rows = [g for g in groups if (*g, "R3", "M0", "false_zero") in tab.index]
        ax.set_yticks(range(len(rows)), [names[groups.index(g)] for g in rows])
        ax.set_ylim(len(rows) - 0.45, -0.55)
        for i, g in enumerate(rows):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, fc="#F3F6F9", zorder=-1)
            if j < 7:
                h = [
                    "profile",
                    "position",
                    "direction",
                    "spread",
                    "peak",
                    "false_zero",
                    "rmse",
                ][j]
                for l, m in enumerate(series):
                    dot(
                        ax,
                        (*g, m, "M0", h),
                        i + (l - 2) * 0.161,
                        m,
                        100 if j == 5 else 1,
                    )
            if j == 8:
                for l, m in enumerate(["M0", "B2", "R1", "R2", "R3"]):
                    dot(
                        ax,
                        (*g, m, "O" if m == "M0" else "O-" + m, "rmse"),
                        i + (l - 2) * 0.161,
                        m,
                        pct=True,
                    )
        if j == 5:
            ax.set_xlabel("Reconstruction ≥1 where truth = 0", fontsize=8)
        if j == 6:
            ax.set_xlabel("8 h core centre MAE unchanged for R1–R3", fontsize=8)
        if j == 7:
            ax.set_yticklabels(["0–150", "150–300", "300–600", "600–1000"])
            for l, g in enumerate(groups):
                for i in range(4):
                    dot(
                        ax,
                        (*g, "R3", "M0", "distance" + str(i)),
                        i + (l - 1.5) * 0.19,
                        ["M0", "R1", "R2", "R3"][l],
                    )
            ax.set_xlabel(
                "RMSE gain   ·   8 h   Polar (graphite), SSUSI (blue)\nIrregular   Polar (teal), SSUSI (purple)",
                fontsize=8,
            )
        if j == 8:
            ax.set_xlabel("Matched processing   ·   Graphite   M0 vs O", fontsize=8)
    f.legend(
        handles=[
            Line2D([], [], color=colors[h], marker="o", ms=5, label=h) for h in series
        ],
        ncol=5,
        loc="center",
        bbox_to_anchor=(0.29, 0.932),
    )
    f.text(
        0.53,
        0.932,
        "a–h   Gains over M0     •     Positive favours method     •     ≥10 UTC dates",
        fontsize=9,
        va="center",
    )
    save(f, 4)


if __name__ == "__main__":
    natural("polar", 1)
    natural("ssusi", 2)
    controlled()
    quantitative()
