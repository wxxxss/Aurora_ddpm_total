"""Six manuscript panels. Read exact aggregates, never tune the model or choose cases here."""

from statistics_oi import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, Normalize
from matplotlib.patches import Patch

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "savefig.facecolor": "white",
    }
)
figdir = root / "figures"
tab = pd.read_csv(out / "summary.csv").set_index(["group", "method"])
pair = pd.read_csv(out / "paired.csv")
alph = pd.read_csv(out / "gains.csv")
pal = dict(
    A="#64717f",
    B="#007d72",
    C="#b36c10",
    D="#315fc5",
    E="#b1446b",
    F="#7955a2",
    H="#95643f",
    G="#2490a9",
    A1="#90a9bc",
    A2="#88608b",
    I="#8b8b8b",
    O="#9b732d",
    R="#536576",
    M="#c7774f",
)


def val(group, m, col):
    return tab.loc[(group, m), col] if (group, m) in tab.index else np.nan


def title(ax, j, s):
    ax.set_title(s, pad=10)
    ax.text(-0.12, 1.06, "abcdefghijklmno"[j], weight="bold", transform=ax.transAxes, fontsize=13)


def save(fig, num):
    fig.savefig(figdir / f"Figure_{num}.png", dpi=320, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def axes(h=6.6):
    fig, ax = plt.subplots(2, 2, figsize=(10.4, h))
    fig.subplots_adjust(wspace=0.3, hspace=0.53, top=0.91, bottom=0.13)
    return fig, ax.flat


def panel(ax, xx, groups, methods, col, yl):
    for j, m in enumerate(methods):
        ax.plot(
            np.arange(len(xx)),
            [val(k, m, col) for k in groups],
            color=pal[m],
            marker="os^DvP"[j],
            label=m,
        )
    ax.set_xticks(range(len(xx)), xx)
    ax.set_ylabel(yl)
    ax.grid(axis="y", alpha=0.18)


def globe(ax, a, cmap, norm, hide=None):
    theta = (np.arange(97) - 0.5) * np.pi / 48
    radius = np.clip(90 - (50 + (np.arange(81) - 0.5) * 40 / 79), 0, 40)
    ax.set_theta_zero_location("S")
    ax.set_ylim(0, 40)
    ax.set_facecolor("#dce1e6")
    ax.grid(False)
    base = ax.pcolormesh(theta, radius, a, cmap=cmap, norm=norm, shading="flat", rasterized=True)
    if hide is not None:
        ax.contourf(
            mlt * np.pi / 12, 90 - lat, hide.astype(int), levels=[0.5, 1.5], colors=["#f9d395"]
        )
    ax.set_xticks(np.arange(4) * np.pi / 2, ["00", "06", "12", "18"])
    ax.set_yticks([10, 20, 30], ["80°", "70°", "60°"])
    ax.set_rlabel_position(48)
    ax.tick_params(axis="x", pad=-1, labelsize=8)
    ax.tick_params(axis="y", labelsize=6, colors="#475569")
    ax.grid(color="#8fa3b1", alpha=0.58, linewidth=0.48)
    ax.spines["polar"].set_linewidth(0.55)
    return base


def one():
    fig = plt.figure(figsize=(11.6, 7.7))
    gs = fig.add_gridspec(2, 3, wspace=0.44, hspace=0.47, bottom=0.15, top=0.89)
    for i, k in enumerate([1997, 2006]):
        z = read(cache / f"inventory{k}.json")
        ax = fig.add_subplot(gs[i, 0], projection="polar")
        g = globe(ax, np.load(cache / f"map{k}.npy") * 100, "cividis", Normalize(0, 100))
        ax.set_title(
            ("Polar 1997" if not i else "SSUSI 2006") + f"   ·   {z['n']:,} / {z['dates']} d",
            pad=13,
            fontsize=10,
        )
        ax.text(-0.1, 1.11, "ad"[i], weight="bold", transform=ax.transAxes, fontsize=13)
        for j, which in enumerate(["joint", "support"]):
            ax = fig.add_subplot(gs[i, j + 1])
            counts = np.array(z["matrix"]["20"][which]["n"])
            days = np.array(z["matrix"]["20"][which]["dates"])
            ax.imshow(counts, cmap="Blues", vmin=0, vmax=z["n"])
            for u in range(8):
                for v in range(8):
                    ax.text(
                        v,
                        u,
                        str(counts[u, v]) if counts[u, v] else "–",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if counts[u, v] > 0.59 * z["n"] else "#182738",
                    )
            ax.set_xticks(range(8), range(1, 9))
            ax.set_yticks(range(8), range(1, 9))
            title(ax, i * 3 + j + 1, ("Joint coverage", "Feasible masks")[j])
            ax.set_xlabel(("Sector", "Target sector")[j])
            ax.set_ylabel(("Sector", "Input sector")[j])
    fig.colorbar(
        g,
        cax=fig.add_axes([0.133, 0.067, 0.19, 0.016]),
        orientation="horizontal",
        label="Direct coverage (%)",
    )
    fig.text(
        0.64,
        0.055,
        "60–80° MLAT    ·    ≥20% per sector    ·    S1–S8 from 00 MLT in 3 h steps",
        ha="center",
    )
    save(fig, 1)


def two():
    fig, aa = axes(7.2)
    for i, (group, names) in enumerate(
        [
            ("polar", ["A", "H", "O", "I", "R"]),
            ("ssusi", ["A", "A1", "A2", "B", "C", "D", "G", "H", "O", "I"]),
        ]
    ):
        ax = aa[i]
        idx = np.arange(len(names))
        for j, col in enumerate(["mae", "rmse"]):
            ax.bar(
                idx + (j - 0.5) * 0.38,
                [val(group, m, col) for m in names],
                0.36,
                color=["#44a797", "#335887"][j],
                label=col.upper(),
            )
        ax.set_xticks(idx, names)
        ax.set_ylabel("Flux error")
        ax.legend(ncol=2, loc="upper right")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        title(ax, i, ["Polar   ·   26 cases, no fit", "SSUSI   ·   27 cases"][i])
    for j, col in enumerate(["rmse", "mae5"]):
        ax = aa[j + 2]
        for i, name in enumerate(["D-B", "B-A", "D-C", "D-E", "D-F", "D-H"]):
            r = pair[(pair.group == "ssusi") & (pair.pair == name) & (pair.metric == col)].iloc[0]
            ax.plot([r.lo, r.hi], [i, i], color=pal[name[0]], lw=2)
            ax.scatter(r.delta, i, color=pal[name[0]], zorder=4)
        ax.axvline(0, color="0.3", ls="--", lw=0.8)
        ax.set_yticks(range(6), ["D − B", "B − A", "D − C", "D − E", "D − F", "D − H"])
        ax.invert_yaxis()
        ax.set_xlabel("Paired difference   ·   95% CI")
        title(ax, j + 2, ["SSUSI   ·   RMSE", "SSUSI   ·   MAE at flux ≥5"][j])
    save(fig, 2)


def three():
    fig, aa = axes()
    labels = ["≥1", "≥2", "≥5", "≥10"]
    tags = ["1", "2", "5", "10"]
    for j, col in enumerate(["pred", "bias"]):
        ax = aa[j]
        if not j:
            ax.plot(
                labels, [val("ssusi", "A", "truth" + k) for k in tags], "ko--", label="Observed"
            )
        for i, m in enumerate("ABDC"):
            ax.plot(
                labels,
                [val("ssusi", m, col + k) for k in tags],
                marker="os^D"[i],
                color=pal[m],
                label=m,
            )
        ax.set_ylabel("Flux" if not j else "Signed bias")
        ax.set_xlabel("Observed flux threshold")
        if not j:
            ax.legend(ncol=3)
        title(ax, j, ["SSUSI   ·   Conditional means", "SSUSI   ·   High-flux bias"][j])
    for j, (key, ms) in enumerate([("polar", "AHOIR"), ("ssusi", "ABCDHOI")]):
        ax = aa[j + 2]
        x = np.arange(len(ms))
        for i, col in enumerate(["peak", "grad"]):
            ax.bar(
                x + (i - 0.5) * 0.38,
                [val(key, m, col) for m in ms],
                0.35,
                label=["Peak", "Gradient"][i],
                color=["#325889", "#3b9f92"][i],
            )
        ax.set_xticks(x, list(ms))
        ax.axhline(1, ls="--", color="0.3", lw=0.9)
        ax.set_ylim(0, max(1.26, ax.get_ylim()[1] * 1.25))
        ax.set_ylabel("Median ratio")
        ax.legend(ncol=2)
        title(ax, j + 2, ["Polar", "SSUSI"][j] + "   ·   Amplitude recovery")
    save(fig, 3)


def four():
    fig, aa = axes(7)
    ax = aa[0]
    for i, m in enumerate("BCDEFM"):
        ax.scatter(i, val("ssusi", m, "rmse"), color=pal[m], s=48)
    ax.set_xticks(range(6), list("BCDEFM"))
    ax.grid(axis="y", alpha=0.18)
    ax.set_ylabel("RMSE")
    title(ax, 0, "SSUSI   ·   Prediction error")
    ax = aa[1]
    for j, m in enumerate("BD"):
        g = alph[(alph.group == "ssusi") & (alph.method == m)]
        ax.errorbar(
            g.sector + (j - 0.5) * 0.16,
            g.alpha,
            yerr=g.sd,
            color=pal[m],
            fmt="o-",
            capsize=2,
            label=m,
        )
    ax.axhline(1, color="0.35", lw=0.7, ls="--")
    ax.set_xticks(range(1, 9))
    ax.set_xlabel("MLT sector")
    ax.set_ylabel("Gain   ·   mean ± SD")
    ax.legend(ncol=2)
    title(ax, 1, "Sector modulation")
    ax = aa[2]
    for i, m in enumerate("EMF"):
        ax.bar(
            np.arange(3) + (i - 1) * 0.24,
            [val(k, m, "delta") for k in ["ssusi", "high", "cross"]],
            0.23,
            color=pal[m],
            label=m,
        )
    ax.set_xticks(range(3), ["Main", "High Kp", "2005"])
    ax.set_ylabel("Mean |output − D|")
    ax.legend(ncol=3)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
    title(ax, 2, "Sensitivity to wind replacement")
    ax = aa[3]
    for i, m in enumerate("CEB"):
        keys = ["ssusi_" + k for k in ["dawn", "day", "dusk", "night"]]
        ax.bar(
            np.arange(4) + (i - 1) * 0.25,
            [val(k, m, "rmse") - val(k, "D", "rmse") for k in keys],
            0.24,
            color=pal[m],
            label=m,
        )
    ax.set_xticks(range(4), ["Dawn", "Day", "Dusk", "Night"])
    ax.set_ylabel("RMSE difference vs D")
    ax.axhline(0, color="0.25", lw=0.6)
    ax.legend(ncol=3)
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] + np.ptp(ax.get_ylim()) * 0.25)
    title(ax, 3, "Error reduction with history")
    save(fig, 4)


def five():
    fig, aa = axes(7.2)
    x = ["≤0.5", "0.5–1", "1–2", "2–3", "3–4", ">4"]
    names = ["ssusi_r" + str(i) for i in range(6)]
    panel(aa[0], x[:5], names[:5], "ABCD", "rmse", "RMSE")
    aa[0].set_xlabel("Nearest observed MLT column (h)")
    aa[0].legend(ncol=4)
    title(aa[0], 0, "SSUSI   ·   Distance to support")
    ax = aa[1]
    keys = ["ssusi_quiet", "ssusi_mid", "high", "control", "cross", "night05"]
    xx = ["≤3", "(3, 5]", ">5", "Control", "2005", "Night\n2005"]
    for j, m in enumerate("ABCD"):
        ax.bar(
            np.arange(len(xx)) + (j - 1.5) * 0.2,
            [val(k, m, "rmse") for k in keys],
            0.19,
            color=pal[m],
            label=m,
        )
    ax.set_xticks(np.arange(6), xx)
    ax.set_ylabel("RMSE")
    ax.legend(ncol=4)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
    title(ax, 1, "Kp and independent cohorts")
    for i, (col, name, unit) in enumerate(
        [
            ("center", "Centre latitude", "MAE (°)"),
            ("jump", "Seam discontinuity", "Mean absolute flux jump"),
        ]
    ):
        ax = aa[i + 2]
        for j, m in enumerate("ABCD"):
            ax.bar(
                np.arange(4) + (j - 1.5) * 0.2,
                [val(k, m, col) for k in ["ssusi", "high", "control", "cross"]],
                0.19,
                color=pal[m],
                label=m,
            )
        ax.set_xticks(range(4), ["Main", "High Kp", "Control", "2005"])
        ax.set_ylabel(unit)
        title(ax, i + 2, name)
    save(fig, 5)


def six():
    fig = plt.figure(figsize=(15.8, 8.5))
    gs = fig.add_gridspec(
        3, 6, width_ratios=[1] * 5 + [1.35], wspace=0.43, hspace=0.81, top=0.9, bottom=0.17
    )
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_over("#df5b36")
    norm = PowerNorm(0.5, vmin=0, vmax=12)
    for i, key in enumerate(["polar", "ssusi", "strong"]):
        if i < 2:
            data = dict(np.load(cache / f"t_{key}.npz"))
            j = [4, 21][i]
            if not data["ok"][j]:
                j = np.where(data["ok"])[0][np.argmin(data["t"][data["ok"]])]
            y, v, f, t, h, c = [data[k][j] for k in ["y", "v", "f", "t", "target", "c"]]
            z = {"A": f.mean(0)}
            if not i:
                z["H"] = data["h"][j].mean(0)
                z["R"] = baseline(y, v, data["o"][j])["R"]
            else:
                for m in "BD":
                    z[m] = final(
                        y, v, f, np.load(cache / "g_ssusi.npz")[m][data["ok"][:j].sum()]
                    ).mean((0, 1, 2))
            maps0 = [("Observed", y), ("Input", np.where(v, y, np.nan))] + list(z.items())
            latmask = b[:, None] & h
            top = "Polar / UVI" if not i else "F16 / SSUSI"
        else:
            a = np.load(cache / "strong.npz")
            y = a["y"]
            f = a["f"]
            v = np.isfinite(y)
            t = read(C / "ssusi/cases.json")[2]["t"]
            z = {"A": f.mean(0)}
            for m in "BCF":
                z[m] = final(y, v, f, np.load(cache / "g_strong.npz")[m][0]).mean((0, 1, 2))
            maps0 = [("Observed", y)] + list(z.items())
            latmask = b[:, None] & ~v & ((mlt >= 21) | (mlt < 3))
            top = "F16 / SSUSI   ·   Natural gap"
        for col, (name, mat) in enumerate(maps0):
            ax = fig.add_subplot(gs[i, col], projection="polar")
            gg = globe(ax, mat, cmap, norm, h if i < 2 and col == 1 else None)
            if name in z:
                ax.contour(
                    np.arange(97) * np.pi / 48,
                    90 - lat,
                    np.c_[v, v[:, 0]].astype(float),
                    levels=[0.5],
                    colors="white",
                    linewidths=0.42,
                )
            ax.set_title(name, pad=12, fontsize=10)
            if col == 0:
                xy = ax.get_position()
                fig.text(
                    xy.x0 - 0.014,
                    xy.y1 + 0.075,
                    "abc"[i] + "     " + top + "     /     " + str(utc(t))[:19] + " UTC",
                    weight="bold",
                    fontsize=11,
                )
        ax = fig.add_subplot(gs[i, 5])
        for m, mat in ([("Obs", y)] if i < 2 else []) + list(z.items()):
            ax.plot(
                lat[b],
                np.nanmean(np.where(latmask, mat, np.nan), 1)[b],
                label=m,
                color=pal.get(m, "black"),
                lw=1.3,
            )
        ax.set_title("Held-out profile" if i < 2 else "Unobserved night", fontsize=10)
        ax.set_xlabel("MLAT (°)")
        ax.set_ylabel("Flux", labelpad=1)
        ax.legend(ncol=2, fontsize=7, loc="upper right")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.38)
    fig.colorbar(
        gg,
        cax=fig.add_axes([0.26, 0.065, 0.48, 0.018]),
        extend="max",
        orientation="horizontal",
        ticks=[0, 1, 3, 6, 9, 12],
        label="Electron energy flux (erg cm$^{-2}$ s$^{-1}$)   ·   square-root scale",
    )
    fig.legend(
        handles=[
            Patch(color="#dce1e6", label="Native gap"),
            Patch(color="#f9d395", label="Withheld"),
            Patch(color="#df5b36", label=">12"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.88, 0.991),
        ncol=3,
    )
    save(fig, 6)


if __name__ == "__main__":
    for fn in [one, two, three, four, five, six]:
        fn()
        print(fn.__name__)
