"""Four manuscript panels from the locked seed and date-cluster summaries."""

from plot_boundary import (
    plt,
    cmap,
    norm,
    map_panel,
    theta,
    radius,
    grey,
    gold,
    Patch,
    Line2D,
    MaxNLocator,
)
from sources2d import np, pd, cache, root, config, utc, b
from ridges import R, xy, grid, perp, area
from apply2d import path
from stats2d import primary

colors = {
    "M0": "#293646",
    "B2": "#DA6B24",
    "D1": "#2979BB",
    "D2": "#008770",
    "D3": "#814CAB",
    "O": "#8D7657",
    "O-D3": "#B53C68",
    "Truth": "#141923",
}


def save(f, num):
    f.savefig(root / "figures" / f"Figure_{num}.png", dpi=600)
    plt.close(f)


def bar(f, x, y, w):
    cb = f.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=f.add_axes([x, y, w, 0.012]),
        orientation="horizontal",
        ticks=[0, 1, 4, 9, 16, 25, 32],
    )
    cb.set_label("Electron energy flux  (erg cm$^{-2}$ s$^{-1}$)", labelpad=1)


def title(f, name):
    f.text(0.5, 0.981, name, ha="center", va="top", weight="bold", fontsize=14)


def tag(ax, label):
    ax.set_title(
        label, weight="bold", fontsize=9, pad=6, color=colors.get(label, "black")
    )


def stamp(ax, s="fallback"):
    ax.text(
        0.5,
        0.095,
        s,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7,
        bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none", alpha=0.93),
    )


def zoom(ax, z, loc, match=None):
    r = np.deg2rad(radius)[:, None] * R
    x = r * np.sin(theta) - loc[0]
    y = -r * np.cos(theta) - loc[1]
    ax.pcolormesh(x, y, z, cmap=cmap, norm=norm, shading="flat")
    ax.set(
        xlim=(-800, 800),
        ylim=(-800, 800),
        aspect="equal",
        xticks=[-500, 0, 500],
        yticks=[],
    )
    ax.tick_params(axis="x", length=2, pad=2, labelsize=7)
    ax.set_facecolor(grey)
    if match is not None:
        for a, t, w, col in [
            ("start", "t", "width", "white"),
            ("generated", "gt", "gw", "#FFCA68"),
        ]:
            p = match[a] - loc
            for vec, style in [(match[t] * 235, "-"), (perp(match[t]) * match[w], ":")]:
                ax.plot(*np.stack([p - vec, p + vec]).T, color=col, lw=1.2, ls=style)
            ax.scatter(*p, s=11, color=col, edgecolor="black", lw=0.3, zorder=4)


def natural(s, num):
    f = plt.figure(figsize=(14.6, 12.0))
    title(
        f,
        ("Polar/UVI" if s == "polar" else "F16/SSUSI")
        + "   |   Natural reconstruction and 2D continuity",
    )
    gs = f.add_gridspec(
        6,
        8,
        left=0.095,
        right=0.988,
        top=0.912,
        bottom=0.097,
        wspace=0.085,
        hspace=0.18,
    )
    main = config["primary"][s]
    order = ["Observed", "O", "M0", "B2", "D1", "D2", "D3", "O-D3"]
    for ii, i in enumerate(config["figures"]["natural"]):
        y, v, q, c, t, pred, params = pd.read_pickle(path(s, "natural", i))
        matches = params[main, 0]
        if matches:
            loc = (matches[0]["start"] + matches[0]["generated"]) / 2
        else:
            _, arcs = pd.read_pickle(cache / ("contacts_" + path(s, "natural", i).name))
            loc = xy[arcs[0]["anchor"]]
        for l, m in enumerate([main, "U" if main == "C" else "C", main]):
            row = 3 * ii + l
            a = pred[m, 0]
            for col, h in enumerate(order):
                z = np.where(v, y, np.nan) if h == "Observed" else a[h]
                if l < 2:
                    ax = f.add_subplot(gs[row, col], projection="polar")
                    map_panel(ax, z, show_mlt=(col == 0))
                    if row == 0:
                        tag(ax, "OVATION" if h == "O" else h)
                    if col == 0 and l == 0:
                        ax.scatter(
                            np.arctan2(loc[0], -loc[1]),
                            np.linalg.norm(loc) * 180 / (np.pi * R),
                            s=100,
                            facecolors="none",
                            edgecolors="#F37B34",
                            lw=1.1,
                            zorder=6,
                        )
                    if h in ("D1", "D2", "D3", "O-D3") and np.array_equal(
                        z, a["O" if h == "O-D3" else "M0"]
                    ):
                        stamp(ax)
                else:
                    ax = f.add_subplot(gs[row, col])
                    zoom(ax, z, loc, matches[0] if matches and col == 2 else None)
                    if col == 0:
                        ax.set_yticks([-500, 0, 500])
                        ax.tick_params(axis="y", labelsize=6, length=2, pad=1)
                if col == 0:
                    bounds = ax.get_position()
                    cy = (bounds.y0 + bounds.y1) / 2
                    name = "Conditional" if m == "C" else "Unconditional"
                    label = (
                        (
                            utc(t).strftime("%d %b %Y\n%H:%M:%S UT") + "\n\n"
                            if l == 0
                            else ""
                        )
                        + name
                        if l != 2
                        else "Detail\n(km)"
                    )
                    f.text(
                        0.042,
                        cy + 0.002,
                        label,
                        ha="center",
                        va="center",
                        fontsize=8.4,
                        linespacing=1.5,
                    )
                    f.text(
                        0.012,
                        bounds.y1 - 0.003,
                        "abcdef"[row],
                        weight="bold",
                        fontsize=12,
                    )
    bar(f, 0.34, 0.047, 0.32)
    f.text(
        0.018,
        0.042,
        "Grey   No observation\nOrange ring   Detail centre",
        fontsize=8,
        va="center",
        linespacing=1.7,
    )
    f.text(
        0.712,
        0.042,
        "M0 detail   Observed (white) and generated (gold)\nSolid   Tangent      Dotted   ±1 σ width",
        fontsize=8,
        va="center",
        linespacing=1.7,
    )
    save(f, num)


def controlled():
    f = plt.figure(figsize=(15.6, 8.65))
    title(f, "Controlled masking   |   Recovery against withheld observations")
    gs = f.add_gridspec(
        4,
        8,
        left=0.08,
        right=0.958,
        top=0.87,
        bottom=0.15,
        wspace=0.15,
        hspace=0.29,
        width_ratios=[1] * 7 + [1.7],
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
        m = config["primary"][s]
        y, v, q, c, t, pred, _ = pd.read_pickle(path(s, k, i))
        a = pred[m, 0]
        labels, contacts = pd.read_pickle(cache / ("contacts_" + path(s, k, i).name))
        arc = next(h for h in contacts if h.get("measurable"))
        origin = xy[arc["anchor"]]
        for l, h in enumerate(["Truth", "Masked", "O", "M0", "B2", "D3", "O-D3"]):
            ax = f.add_subplot(gs[j, l], projection="polar")
            z = y if l <= 1 else a[h]
            map_panel(
                ax,
                np.where(v | q, z, np.nan),
                mask=q if l == 1 else None,
                show_mlt=l == 0,
            )
            if l == 0:
                ax.scatter(
                    np.arctan2(origin[0], -origin[1]),
                    np.linalg.norm(origin) * 180 / (np.pi * R),
                    s=80,
                    facecolors="none",
                    edgecolors="#F37B34",
                    lw=1.2,
                    zorder=6,
                )
                pos = ax.get_position()
                text = (
                    ("Polar C" if s == "polar" else "SSUSI U")
                    + "\n"
                    + ("8 h" if k == "main" else "Irregular")
                )
                f.text(
                    0.039,
                    (pos.y0 + pos.y1) / 2,
                    text + "\n\n" + utc(t).strftime("%d %b %Y\n%H:%M UT"),
                    fontsize=8.5,
                    va="center",
                    ha="center",
                    linespacing=1.35,
                )
                f.text(0.01, pos.y1, "abcd"[j], weight="bold", fontsize=12)
            if h in ["D3", "O-D3"] and np.array_equal(
                z[q], a["M0" if h == "D3" else "O"][q]
            ):
                stamp(ax, "unchanged in Q")
            if j == 0:
                tag(ax, "OVATION" if h == "O" else h)
        ax = f.add_subplot(gs[j, -1])
        if j == 0:
            tag(ax, "Hidden transverse profile")
        rel = xy - origin
        ids = np.flatnonzero(q.ravel() & (np.linalg.norm(rel, axis=1) <= 630))
        x = rel[ids] @ arc["normal"] - arc["transverse"][0]
        xp = np.arange(-525, 526, 75)
        w = area.ravel()[ids] * np.exp(-0.5 * ((xp[:, None] - x) / 65) ** 2)
        good = abs(xp[:, None] - x).min(1) <= 105
        for h, style in [
            ("Truth", "-"),
            ("M0", "-"),
            ("B2", ":"),
            ("D3", "--"),
            ("O-D3", "-."),
        ]:
            z = y if h == "Truth" else a[h]
            flux = w @ z.ravel()[ids] / np.maximum(w.sum(1), 1e-8)
            ax.plot(
                xp[good],
                flux[good],
                ls=style,
                color=colors[h],
                lw=1.55,
                label=h,
                marker="." if h == "Truth" else None,
            )
        ax.axvline(0, color="#818999", lw=0.55, zorder=0)
        ax.set_ylim(bottom=0)
        ax.set_xlim(-540, 540)
        ax.set_xticks([-450, 0, 450])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.tick_right()
        ax.spines["right"].set_visible(True)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    ax.set_xlabel("Distance from truth centre (km)", fontsize=8)
    bar(f, 0.365, 0.065, 0.25)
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
                mec="#F37B34",
                label="Local contact",
            ),
        ],
        loc="center left",
        bbox_to_anchor=(0.01, 0.058),
        ncol=3,
        fontsize=8,
        handlelength=1.2,
    )
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="center right",
        bbox_to_anchor=(0.993, 0.052),
        ncol=5,
        fontsize=8,
        columnspacing=1.1,
    )
    save(f, 3)


def quantitative():
    table = pd.read_pickle(cache / "paired.pkl")
    table = table[
        (table.subset == "all")
        & (table.dates >= 10)
        & (table.model == table.sat.map(config["primary"]))
    ]
    table = table.set_index(["sat", "kind", "method", "ref", "metric"])
    f, axes = plt.subplots(3, 3, figsize=(14.8, 10.6))
    f.subplots_adjust(
        top=0.864, bottom=0.072, left=0.085, right=0.982, wspace=0.39, hspace=0.39
    )
    title(f, "Structural continuity   |   Paired gains and 95% confidence intervals")
    gs = [
        ("polar", "main"),
        ("ssusi", "main"),
        ("polar", "irregular"),
        ("ssusi", "irregular"),
    ]
    gl = ["Polar  8 h", "SSUSI  8 h", "Polar  irregular", "SSUSI  irregular"]

    def dot(ax, x, y, h, pct=False):
        if x not in table.index:
            return
        a = table.loc[x]
        value, lo, hi = (a.pct, a.pct_lo, a.pct_hi) if pct else (a.gain, a.lo, a.hi)
        ax.plot([lo, hi], [y, y], c=colors[h], lw=1.5, solid_capstyle="round")
        ax.scatter(
            value, y, s=21, color=colors[h], zorder=4, lw=0.35, edgecolor="white"
        )

    names = [
        "Transverse position (km)",
        "Tangent angle (°)",
        "Transverse width (km)",
        "Recovery (percentage points)",
        "Flux RMSE (erg cm$^{-2}$ s$^{-1}$)",
        "Core centre (°)",
        "D3 position gain by distance (km)",
        "DDPM vs OVATION · RMSE gain (%)",
        "D3 application rate (%)",
    ]
    for j, ax in enumerate(axes.ravel()):
        ax.set_title(
            "abcdefghi"[j] + "    " + names[j],
            fontsize=10.5,
            loc="left",
            weight="bold",
            pad=9,
        )
        ax.grid(axis="x", alpha=0.2)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(3.55, -0.55)
        ax.set_yticks(range(4), gl)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        for l in [0, 2]:
            ax.axhspan(l - 0.5, l + 0.5, fc="#F3F6F9", zorder=-1)
        if j != 8:
            ax.axvline(0, color="#535C63", ls="--", lw=0.85, zorder=1)
        for i, g in enumerate(gs):
            if j < 6:
                for n, h in enumerate(["B2", "D1", "D2", "D3"]):
                    dot(ax, (*g, h, "M0", primary[j]), i + (n - 1.5) * 0.195, h)
            if j == 7:
                for n, (h, r) in enumerate([("M0", "O"), ("D3", "O-D3")]):
                    dot(ax, (*g, h, r, "rmse"), i + (n - 0.5) * 0.33, h, True)
            if j == 8:
                for n, h in enumerate(["effective", "q_effect"]):
                    dot(
                        ax,
                        (*g, "D3", "zero", h),
                        i + (n - 0.5) * 0.33,
                        "D3" if n == 0 else "M0",
                    )
        if j == 5:
            ax.set_yticks([0, 1], gl[:2])
            ax.set_ylim(1.55, -0.55)
        if j == 6:
            ax.set_yticklabels(["0–150", "150–300", "300–600", ">600"])
            for l, g in enumerate(gs):
                for i in range(4):
                    dot(
                        ax,
                        (*g, "D3", "M0", "pos" + str(i)),
                        i + (l - 1.5) * 0.18,
                        ["M0", "D1", "D2", "D3"][l],
                    )
            ax.set_xlabel(
                "8 h   Polar (graphite), SSUSI (blue)\nIrregular   Polar (teal), SSUSI (purple)",
                fontsize=8,
            )
        if j == 7:
            ax.set_xlabel("Graphite   M0 vs O      Purple   D3 vs O-D3", fontsize=8)
        if j == 8:
            ax.set_xlim(-1, 105)
            ax.set_xlabel(
                "Purple   Any missing cell      Graphite   Within Q", fontsize=8
            )
    f.legend(
        handles=[
            Line2D([], [], color=colors[h], marker="o", ms=5, label=h)
            for h in ["B2", "D1", "D2", "D3"]
        ],
        ncol=4,
        loc="center",
        bbox_to_anchor=(0.29, 0.93),
    )
    f.text(
        0.545,
        0.93,
        "a–g   Gains over M0     •     Positive favours method     •     ≥10 UTC dates",
        fontsize=9,
        va="center",
    )
    save(f, 4)


if __name__ == "__main__":
    natural("polar", 1)
    natural("ssusi", 2)
    controlled()
    quantitative()
