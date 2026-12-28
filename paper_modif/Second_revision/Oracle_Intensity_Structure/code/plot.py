"""Oracle diagnostic using held-out truth. Not an operational prediction."""

from solve import *
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import PowerNorm, ListedColormap
from matplotlib.lines import Line2D

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "axes.labelsize": 9,
        "font.size": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 1.5,
        "lines.markersize": 5,
    }
)
blue = "#285e9c"
red = "#c24d2b"
teal = "#058374"
grey = "#666e7a"
purple = "#82519a"
color = {"A": blue, "H": red, "O": teal}
styles = {"A": "o", "H": "^", "O": "s"}
groups = ["polar", "ssusi"]
name = ["Polar / UVI", "F16 / SSUSI"]
series = ["O0", "O1U", "O2U", "O3U"]
labs = ["Original", "Global", "8 sectors", "Per MLT"]
tab = pd.read_csv(out / "summary.csv").set_index(["group", "scope", "model", "stage"])
dec = pd.read_csv(out / "decomposition.csv").set_index(["group", "model"])


def save(fig, j):
    fig.text(0.5, 0.009, notice, ha="center", fontsize=8, color="#394454")
    fig.savefig(
        root / f"figures/Figure_{j}.png", dpi=600, bbox_inches="tight", pad_inches=0.13
    )
    plt.close(fig)


def canvas(head, w=10, h=7, n=2):
    fig, axs = plt.subplots(2, n, figsize=(w, h))
    fig.subplots_adjust(
        hspace=0.55, wspace=0.34, top=0.82, bottom=0.135, left=0.085, right=0.97
    )
    fig.suptitle(head, weight="bold", fontsize=14, y=0.987)
    return fig, axs.flatten()


def title(ax, i, s):
    ax.set_title(s, pad=10)
    ax.text(
        -0.12, 1.06, "abcdef"[i], transform=ax.transAxes, fontsize=12, weight="bold"
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.55, color="#e2e6ea")


def key(fig, suffix=""):
    h = [
        Line2D([], [], color=color[m], marker=styles[m], label=l)
        for m, l in zip(
            "AHO",
            ["A   Unconditional DDPM", "H   Conditional DDPM", "O   Direct OVATION"],
        )
    ]
    if suffix:
        h.append(Line2D([], [], linestyle="none", label=suffix))
    fig.legend(handles=h, ncol=len(h), loc="upper center", bbox_to_anchor=(0.5, 0.944))


def one():
    fig, x = canvas("Oracle intensity correction limits")
    key(fig, "a–b   Mean and 95% date CI")
    for i, k in enumerate(groups):
        ax = x[i]
        title(ax, i, name[i] + "   ·   Uncapped gains")
        for j, m in enumerate("AHO"):
            rows = [tab.loc[k, "full", m, n] for n in series]
            a = np.arange(4) + 0.08 * (j - 1)
            ax.plot(a, [u.rmse for u in rows], color=color[m], marker=styles[m])
            ax.vlines(
                a,
                [u.rmse_lo for u in rows],
                [u.rmse_hi for u in rows],
                lw=1,
                color=color[m],
            )
        ax.set_xticks(range(4), labs)
        ax.set_ylabel("RMSE (erg cm⁻² s⁻¹)")
    ax = x[2]
    title(ax, 2, "Original SSE by component")
    rows = dec.loc[[(k, m) for k in groups for m in "AHO"]]
    left = np.zeros(6)
    for n, l, col in zip(
        ["global_frac", "sector_frac", "column_frac", "resid"],
        ["Global", "8 sectors", "Per MLT", "Residual"],
        ["#276583", "#35a69e", "#e7ad45", "#d5dbe3"],
    ):
        width = 100 * rows[n].values
        ax.barh(np.arange(6), width, left=left, color=col, label=l, height=0.72)
        if n == "resid":
            for r, v in enumerate(width):
                ax.text(
                    100 - v / 2, r, f"{v:.1f}%", ha="center", va="center", fontsize=8
                )
        left += width
    ax.set_xlim(0, 100)
    ax.set_yticks(range(6), [k + "   " + m for k in ["Polar", "SSUSI"] for m in "AHO"])
    ax.invert_yaxis()
    ax.legend(
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.52, -0.13),
        columnspacing=1,
        handlelength=1.3,
    )
    ax = x[3]
    title(ax, 3, "Cost of restricting gains to 1/12–12")
    for j, m in enumerate("AHO"):
        ax.bar(
            np.arange(4) + (j - 1) * 0.24,
            [100 * dec.loc[(k, m), n] for k in groups for n in ["cap2", "cap3"]],
            0.23,
            color=color[m],
        )
    ax.set_xticks(
        range(4),
        ["Polar\n8 sectors", "Polar\nPer MLT", "SSUSI\n8 sectors", "SSUSI\nPer MLT"],
    )
    ax.set_ylabel("Additional SSE (% of original)")
    save(fig, 1)


def two():
    fig, x = canvas("Intensity-independent auroral structure", 11.6, 7, 3)
    key(fig, "a–e   Original fields")
    for i, (metric, label, unit) in enumerate(
        [
            ("cos", "Profile cosine", "Similarity"),
            ("w1", "Wasserstein distance", "MLAT (°)"),
            ("center", "Centre latitude", "MAE (°)"),
            ("peak_lat", "Peak latitude", "MAE (°)"),
            ("dice5", "Top 5% spatial overlap", "Dice"),
        ]
    ):
        ax = x[i]
        title(ax, i, label)
        for j, m in enumerate("AHO"):
            a = np.arange(2) + (j - 1) * 0.23
            rows = [tab.loc[k, "full", m, "O0"] for k in groups]
            ax.bar(a, [r[metric] for r in rows], 0.21, color=color[m])
            if metric + "_lo" in rows[0]:
                ax.vlines(
                    a,
                    [r[metric + "_lo"] for r in rows],
                    [r[metric + "_hi"] for r in rows],
                    color="black",
                    lw=1,
                )
        ax.set_xticks([0, 1], ["Polar", "SSUSI"])
        ax.set_ylabel(unit)
        if i == 4:
            ax.axhline(0.05, color="black", ls=":", lw=1)
    ax = x[5]
    title(ax, 5, "Shift benefit on safe columns")
    for j, m in enumerate("AHO"):
        ax.bar(
            np.arange(2) + (j - 1) * 0.23,
            [
                100
                * (
                    1
                    - tab.loc[k, "safe", m, "O4"].rmse
                    / tab.loc[k, "safe", m, "O3U"].rmse
                )
                for k in groups
            ],
            0.21,
            color=color[m],
        )
    ax.set_xticks([0, 1], ["Polar", "SSUSI"])
    ax.set_ylabel("RMSE reduction vs per MLT (%)")
    fig.text(
        0.5,
        0.048,
        "Whiskers show 95% date-cluster intervals. Dotted line marks chance overlap.",
        ha="center",
        fontsize=8,
    )
    save(fig, 2)


def three():
    fig, x = canvas("High-flux recovery and spatial limitations", 11.6, 7.3, 3)
    cols = [grey, blue, purple, red]
    fig.legend(
        handles=[
            Line2D([], [], color=cl, marker=mk, label=l)
            for cl, mk, l in zip(
                cols, "so^D", ["Observed", "Original A", "Per MLT", "High-only fit"]
            )
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=4,
    )
    for i, k in enumerate(groups):
        ax = x[i]
        title(ax, i, name[i] + "   ·   A")
        for j, (stage, mt) in enumerate(
            [("O0", "true"), ("O0", "pred"), ("O3U", "pred")]
        ):
            row = tab.loc[k, "full", "A", stage]
            ax.plot(
                range(4),
                [row[mt + str(h)] for h in cfg["thresholds"]],
                color=cols[j],
                marker="so^"[j],
            )
        ax.scatter(
            [2.046, 3.046],
            [
                tab.loc[k, "high" + str(h), "A", "High"]["pred" + str(h)]
                for h in [5, 10]
            ],
            marker="D",
            s=28,
            color=red,
            zorder=5,
            edgecolors="white",
            linewidths=0.45,
        )
        ax.set_xticks(range(4), ["≥1", "≥2", "≥5", "≥10"])
        ax.set_xlabel("Observed flux threshold")
        ax.set_ylabel("Mean flux")
    for i, (mt, s, yl) in enumerate(
        [
            ("mae5", "Bright pixels", "MAE at flux ≥5"),
            ("weak_mae", "Background", "MAE at flux <1"),
        ]
    ):
        ax = x[2 + i]
        title(ax, i + 2, s + "   ·   Same columns")
        for j, stage in enumerate(["O0", "O3U", "High"]):
            ax.bar(
                np.arange(2) + (j - 1) * 0.22,
                [tab.loc[k, "high5", "A", stage][mt] for k in groups],
                0.21,
                color=cols[j + 1],
            )
        ax.set_xticks(range(2), ["Polar", "SSUSI"])
        ax.set_ylabel(yl)
    ax = x[4]
    title(ax, 4, "SSE remaining after per-MLT fit")
    for j, k in enumerate(["high", "control", "cross", "night05"]):
        r = dec.loc[k, "A"]
        ax.bar(j, 100 * r.resid, color=purple, width=0.63)
        ax.vlines(j, 100 * r.resid_lo, 100 * r.resid_hi, color="black", lw=1)
    ax.set_xticks(range(4), ["High Kp", "Control", "2005", "Night 05"])
    ax.set_ylabel("Residual SSE (%)")
    ax.set_ylim(0, 100)
    ax = x[5]
    title(ax, 5, "Transfer across latitude blocks")
    for j, scope in enumerate(["same", "cv"]):
        ys = []
        for k in groups:
            ys.append(
                100
                * (
                    1
                    - tab.loc[k, scope, "A", "O3U"].rmse
                    / tab.loc[k, scope, "A", "O0"].rmse
                )
            )
        ax.bar(
            np.arange(2) + (j - 0.5) * 0.34,
            ys,
            0.32,
            label=["In sample", "Cross-fit"][j],
            color=[purple, "#af99c1"][j],
        )
    ax.set_xticks(range(2), ["Polar", "SSUSI"])
    ax.set_ylabel("RMSE reduction (%)")
    ax.set_ylim(0, 29)
    ax.legend(ncol=2, loc="upper center")
    fig.text(
        0.5,
        0.043,
        "Flux in erg cm⁻² s⁻¹. High-only gains use the stated threshold in a–b and ≥5 in c–d. Whiskers show 95% date CI.",
        ha="center",
        fontsize=8,
    )
    save(fig, 3)


def globe(ax, a, cmap, norm, q, hidden=False):
    theta = (np.arange(97) - 0.5) * np.pi / 48
    radius = np.clip(90 - (50 + (np.arange(81) - 0.5) * 40 / 79), 0, 40)
    ax.set_theta_zero_location("S")
    ax.set_ylim(0, 40)
    ax.set_facecolor("#dce1e6")
    ax.grid(False)
    g = ax.pcolormesh(theta, radius, a, cmap=cmap, norm=norm, shading="flat")
    if hidden:
        ax.pcolormesh(
            theta,
            radius,
            np.ma.masked_where(~q, np.ones(q.shape)),
            cmap=ListedColormap(["#efb963"]),
            shading="flat",
        )
    ax.contour(
        np.arange(97) * np.pi / 48,
        90 - lat,
        np.c_[q, q[:, 0]].astype(float),
        levels=[0.5],
        colors="#de6300" if hidden else "#efb963",
        linewidths=0.7,
    )
    ax.set_xticks(np.arange(4) * np.pi / 2, ["00", "06", "12", "18"])
    ax.set_yticks([10, 20, 30], ["80°", "70°", "60°"])
    ax.set_rlabel_position(46)
    ax.tick_params(axis="x", pad=-1, labelsize=7)
    ax.tick_params(axis="y", labelsize=6, colors="#566774")
    ax.grid(color="#94a4ae", alpha=0.55, linewidth=0.4)
    ax.spines["polar"].set_linewidth(0.5)
    return g


def four():
    fig = plt.figure(figsize=(14.4, 8.1))
    gs = fig.add_gridspec(
        3,
        6,
        width_ratios=[1] * 5 + [1.52],
        wspace=0.46,
        hspace=0.76,
        left=0.037,
        right=0.985,
        top=0.823,
        bottom=0.165,
    )
    fig.suptitle(
        "Representative auroral maps and latitude profiles",
        weight="bold",
        fontsize=15,
        y=0.995,
    )
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_over("#d53f36")
    norm = PowerNorm(0.5, vmin=0, vmax=12)
    lines = {
        "Observed": "#1e252e",
        "OVATION": teal,
        "A": blue,
        "Per MLT": purple,
        "Shift + gain": red,
    }
    fig.legend(
        handles=[Line2D([], [], color=c, label=m) for m, c in lines.items()]
        + [
            Patch(color="#dce1e6", label="Native gap or excluded"),
            Patch(color="#efb963", label="Withheld support"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=7,
    )
    for i, key in enumerate(["polar", "ssusi", "high"]):
        data = load(key)
        if i < 2:
            target = ["1997-01-10 13:19:38", "2006-11-24 11:06:41"][i]
            j = next(
                j for j, t in enumerate(data["t"]) if str(utc(t)).startswith(target)
            )
        else:
            peaks = np.array(
                [u[m & b[:, None]].max() for u, m in zip(data["y"], data["target"])]
            )
            j = np.lexsort((data["t"], abs(peaks - np.median(peaks))))[0]
        y, v, f, t, o, c = [data[k][j] for k in ["y", "v", "f", "t", "o", "c"]]
        q = data["target"][j] & b[:, None]
        gg = dict(np.load(tmp / f"gain_{key}_{j}.npz"))
        z = {"A": f.mean(0, dtype=float)}
        for n, tag in [("O2U", "8 sectors"), ("O3U", "Per MLT")]:
            z[tag] = np.mean([g * gg[f"A_{s}_0_{n}"] for s, g in enumerate(f)], 0)
        field = np.mean(
            [shift(y.astype(float), g.astype(float), v, q)[1]["O4"][0] for g in f], 0
        )
        # Select the three columns around the observed maximum on safe support.
        safe = q & (q.sum(0) >= cfg["min_points"])
        col = np.argmax(np.where(safe, y, -1)) % 96
        use = safe & (abs((np.arange(96) - col + 48) % 96 - 48) <= 1)
        ix = np.where(use.any(0))[0]
        start = mlt[ix[np.argmin((ix - col + 48) % 96 - 48)]]
        end = mlt[ix[np.argmax((ix - col + 48) % 96 - 48)]]
        print(
            key,
            j,
            str(utc(t)),
            c,
            start,
            end,
            y[q].max(),
            [(m, round(a[q].max(), 3)) for m, a in z.items()],
        )
        maps = [("Observed", y), ("Masked input", np.where(v, y, np.nan))] + [
            (l, np.where(v, y, np.where(q, a, np.nan))) for l, a in z.items()
        ]
        for n, (label, a) in enumerate(maps):
            ax = fig.add_subplot(gs[i, n], projection="polar")
            g = globe(ax, a, cmap, norm, q, n == 1)
            if not i:
                ax.set_title(label, pad=13)
            if n == 0:
                p = ax.get_position()
                fig.text(
                    p.x0 - 0.01,
                    p.y1 + (0.082 if i == 0 else 0.042),
                    "abc"[i]
                    + "     "
                    + ["Polar / UVI", "F16 / SSUSI", "F16 / SSUSI   ·   High Kp"][i]
                    + "     /     "
                    + str(utc(t))[:19]
                    + " UTC",
                    weight="bold",
                    fontsize=10,
                )
        ax = fig.add_subplot(gs[i, 5])
        for m, u in [
            ("Observed", y),
            ("OVATION", o),
            ("A", z["A"]),
            ("Per MLT", z["Per MLT"]),
            ("Shift + gain", field),
        ]:
            ax.plot(
                lat[b],
                np.ma.array(u, mask=~use).mean(1)[b],
                label=m,
                color=lines[m],
                lw=1.25,
                ls="--" if m in ["OVATION", "Shift + gain"] else "-",
            )
        ax.set_title(f"{start:.2f}–{end:.2f} MLT", fontsize=9)
        ax.set_xlabel("MLAT (°)", labelpad=1)
        ax.set_ylabel("Flux (erg cm⁻² s⁻¹)", labelpad=2, fontsize=8)
        ax.set_xlim(60, 80)
        ax.set_ylim(bottom=0)
    fig.colorbar(
        g,
        cax=fig.add_axes([0.24, 0.086, 0.52, 0.018]),
        extend="max",
        orientation="horizontal",
        ticks=[0, 1, 3, 6, 9, 12],
        label="Electron energy flux (erg cm⁻² s⁻¹)   ·   square-root scale",
    )
    save(fig, 4)


if __name__ == "__main__":
    for f in [one, two, three, four]:
        f()
        print(f.__name__)
