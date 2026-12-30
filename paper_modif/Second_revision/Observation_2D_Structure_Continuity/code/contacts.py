"""Truth-side audit. Contacts are opportunities, not independent arcs or samples."""

from ridges import xy, area, unit, peaks
from sources2d import np, b, config
from boundary_data import neighbours

ec = config["evaluation"]
threshold = ec["min_signal"]


def moments(vals, ids, r):
    # Linear flux, no background fit, no matching or generated-arc search.
    w = vals[:, ids] * area.ravel()[ids]
    w = w / np.maximum(w.sum(1, keepdims=True), 1.0e-12)
    mu = w @ r
    x = r[None, :, :] - mu[:, None, :]
    cov = (x.transpose(0, 2, 1) * w[:, None, :]) @ x
    ev, vec = np.linalg.eigh(cov)
    t = vec[:, :, 1]
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    ok = (ev[:, 1] > 50**2) & (ev[:, 1] > 1.1 * ev[:, 0]) & ((w > 0).sum(1) >= 4)
    # Orthogonalized quadratic coefficient, reported as unsigned bend per 1000 km.
    u = (x * t[:, None, :]).sum(2)
    h = (x * n[:, None, :]).sum(2)
    sq = u**2 - ev[:, 1, None]
    sq -= u * ((w * sq * u).sum(1) / np.maximum(1, ev[:, 1]))[:, None]
    bend = 2000 * abs((w * sq * h).sum(1)) / np.maximum((w * sq**2).sum(1), 1.0)
    return mu, t, n, np.sqrt(np.maximum(0, ev[:, 0])), ok, bend, w


def deg(t):
    return np.degrees(np.arctan2(t[..., 1], t[..., 0]))


def diff(d):
    return abs((d + 90) % 180 - 90)


def contacts(y, v, q, allz):
    natural = not q.any()
    if natural:
        q = ~v & b[:, None]
    target = neighbours(q)[0]
    distance = neighbours(v)[0].ravel()
    starts = peaks(
        v & b[:, None] & (target <= 360) & (y >= threshold), y / (1 + target / 120), 420
    )
    fields = (
        np.stack(([allz[0]] if natural else [y]) + allz)
        .reshape(len(allz) + 1, -1)
        .astype(float)
    )
    nv = len(fields)
    out = []
    for a in starts:
        r = xy - xy[a]
        length = np.linalg.norm(r, axis=1)
        obs = np.flatnonzero(v.ravel() & (length <= 540))
        near = np.flatnonzero(q.ravel() & (length <= 360))
        if len(near) == 0:
            continue
        ids = np.flatnonzero(q.ravel() & (length <= 630))
        normal = unit(r[ids].mean(0) - r[obs].mean(0))
        signal = fields[:, near].max(1) >= threshold
        row = dict(
            anchor=a,
            normal_deg=deg(normal),
            pixels=len(ids),
            present=signal,
            negative=not signal[0] and not natural,
            true=signal[0] and not natural,
        )
        out.append(row)
        if row["negative"]:
            continue
        ob, ot, on, ow, ok, obend, _ = moments(y.reshape(1, -1), obs, r[obs])
        mu, t, n, width, valid, bend, w = moments(fields, ids, r[ids])
        if ok[0]:
            row.update(
                observed_sd=ow[0],
                angle_jump=np.where(valid, diff(deg(t) - deg(ot[0])), np.nan),
                extension=abs((mu - ob[0]) @ on[0]),
                join=abs(mu @ on[0]),
                width_jump=abs(width - ow[0]),
                bend_jump=abs(bend - obend[0]),
            )
        if natural:
            continue
        # Evaluate all transverse distances and spread in the same true normal frame.
        row["measurable"] = bool(valid[0] and width[0] >= 12)
        row["common"] = bool(row["measurable"] and valid.all() and signal.all())
        if not row["measurable"]:
            continue
        normal = n[0]
        pos = mu @ normal
        sd = np.sqrt(np.maximum(0, w @ (r[ids] @ normal) ** 2 - pos**2))
        ratio = sd / sd[0]
        row.update(
            transverse=pos,
            tangent=t[0],
            normal=normal,
            sd=sd,
            ratio=ratio,
            position=abs(pos - pos[0]),
            direction=diff(deg(t) - deg(t[0])),
            spread=abs(sd - sd[0]),
            bend=abs(bend - bend[0]),
            axis_ok=valid,
        )
        if ok[0]:
            row["turn_error"] = abs(row["angle_jump"] - row["angle_jump"][0])
        row["misplaced"] = row["position"] > ec["position_tolerance_km"]
        row["wrong_angle"] = row["direction"] > ec["angle_tolerance_deg"]
        row["bad_width"] = (ratio < ec["width_ratio"][0]) | (
            ratio > ec["width_ratio"][1]
        )
        row["success"] = (
            valid & signal & ~(row["misplaced"] | row["wrong_angle"] | row["bad_width"])
        )
        # Fixed local tube for distance sensitivity, each band has its own truth normal.
        for j, (lo, hi) in enumerate(zip(ec["breaks"], ec["breaks"][1:])):
            subset = (
                q.ravel()
                & (length <= 1250)
                & (distance > lo)
                & (distance <= hi)
                & (abs(r @ normal - pos[0]) < 520)
            )
            ii = np.flatnonzero(subset)
            if len(ii) < 5 or (fields[:, ii].max(1) < threshold).any():
                continue
            m, tt, nn, ww, good, _, wf = moments(fields, ii, r[ii])
            if not good.all() or ww[0] < 12:
                continue
            p = m @ nn[0]
            sd = np.sqrt(np.maximum(0, wf @ (r[ii] @ nn[0]) ** 2 - p**2))
            row["pos" + str(j)] = abs(p - p[0])
            row["wid" + str(j)] = abs(sd - sd[0])
            row["dir" + str(j)] = diff(deg(tt) - deg(tt[0]))
    return out


def summarize(rows, i):
    true = [a for a in rows if a["true"]]
    neg = [a for a in rows if a["negative"]]
    valid = [a for a in true if a["measurable"]]
    common = [a for a in valid if a["common"]]
    hits = sum(int(a["success"][i]) for a in valid)
    r = dict(
        contacts=len(rows),
        crossings=len(true),
        usable=len(valid),
        common=len(common),
        hits=hits,
        failed=len(true) - hits,
        unmeasurable=len(true) - len(valid),
        lost=sum(not a["present"][i] for a in true),
        recovery=100 * hits / len(true) if true else np.nan,
        dark=len(neg),
        false=sum(a["present"][i] for a in neg),
    )
    for name in ["misplaced", "bad_width", "wrong_angle"]:
        r[name] = sum(
            int(a[name][i] and a["present"][i] and a["axis_ok"][i]) for a in valid
        )

    def avg(source, h):
        vals = [a[h][i] for a in source if h in a and np.isfinite(a[h][i])]
        return np.mean(vals) if vals else np.nan

    for h in ["angle_jump", "extension", "join", "width_jump", "bend_jump"]:
        r[h] = avg(rows, h)
    for h in ["position", "direction", "spread", "ratio", "sd", "turn_error", "bend"]:
        r[h] = avg(common, h)
    for h in ["pos", "wid", "dir"]:
        for j in range(4):
            r[h + str(j)] = avg(valid, h + str(j))
    return r
