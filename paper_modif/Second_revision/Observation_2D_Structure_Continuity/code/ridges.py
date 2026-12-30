"""Local arc matching and orientation-preserving inverse warps in a north-polar plane."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from sources2d import lat, mlt, config
from boundary_data import neighbours

cfg = config["ridge"]
R = 6371.0
rad = R * np.deg2rad(90 - lat)[:, None]
ang = np.pi * mlt / 12
grid = np.stack([rad * np.sin(ang), -rad * np.cos(ang)], -1)
xy = grid.reshape(-1, 2)
tree = cKDTree(xy)
latmap = np.repeat(lat, 96)
edges = np.deg2rad(
    np.clip(
        np.r_[lat - (lat[1] - lat[0]) / 2, lat[-1] + (lat[1] - lat[0]) / 2], -90, 90
    )
)
area = np.broadcast_to(
    (R**2 * np.diff(np.sin(edges)) * 2 * np.pi / 96)[:, None], (80, 96)
)


def perp(v):
    return np.array([-v[1], v[0]])


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def angle(u, v):
    return (
        np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v) + np.pi / 2) % 180 - 90
    )


def peaks(region, flux, spacing):
    ids = np.flatnonzero(region)
    chosen = []
    for j in ids[np.argsort(-flux.ravel()[ids], kind="stable")]:
        if not chosen or np.linalg.norm(xy[chosen] - xy[j], axis=1).min() >= spacing:
            chosen.append(j)
    return chosen


def fit(z, mask, loc):
    ids = np.asarray(tree.query_ball_point(loc, cfg["radius"]), int)
    ids = ids[mask.ravel()[ids]]
    if len(ids) < 8:
        return
    pts = xy[ids] - loc
    a = z.ravel()[ids].astype(float)
    bg = np.quantile(a, 0.18)
    contrast = a.max() - bg
    if contrast < 0.08:
        return
    w = (
        np.maximum(a - bg - 0.08 * contrast, 0) ** 1.35
        * np.exp(-(pts**2).sum(1) / (2 * 340**2))
        * area.ravel()[ids]
    )
    if np.count_nonzero(w) < 5:
        return
    w /= w.sum()
    mu = w @ pts
    r = pts - mu
    ev, vec = np.linalg.eigh((r * w[:, None]).T @ r)
    ratio = ev[1] / max(ev[0], 1)
    if ratio < cfg["min_anisotropy"] or ev[1] < 75**2:
        return
    t = vec[:, 1]
    n = perp(t)
    trans = r @ n
    along = r @ t
    sd = np.sqrt(max(ev[0], 1))
    both = all(
        np.count_nonzero((trans * sign > sd) & (a < bg + 0.5 * contrast)) >= 2
        for sign in (-1, 1)
    )
    coeff = np.polynomial.polynomial.polyfit(along / 300, trans, 2, w=np.sqrt(w))
    curv = 2 * coeff[2] / 90000
    conf = min(1, (ratio - 1) / 1.6) * min(1, contrast / (bg + 0.2))
    return loc + mu, t, sd, both, curv, conf


def anchors(y, v):
    edge = neighbours(~v)[0]
    cand = peaks(
        v
        & (edge <= 175)
        & (y >= cfg["threshold"])
        & (latmap.reshape(v.shape) >= 55)
        & (latmap.reshape(v.shape) <= 83),
        y,
        cfg["nms_km"],
    )
    pts = []
    for j in cand:
        loc = xy[j]
        fit0 = fit(y, v, loc)
        if fit0 is None:
            continue
        p, t, w, both, curve, conf = fit0
        ids = np.array(tree.query_ball_point(loc, 310))
        boundary = unit(
            xy[ids[~v.ravel()[ids]]].mean(0) - xy[ids[v.ravel()[ids]]].mean(0)
        )
        if t @ boundary < 0:
            t = -t
        if t @ boundary < 0.28:
            continue
        n = perp(t)
        start = loc + n * ((p - loc) @ n)
        ahead = tree.query(start + np.array([100, 180, 270, 360])[:, None] * t)[1]
        if (~v.ravel()[ahead]).sum() < 2:
            continue
        nearby = ids[v.ravel()[ids]]
        inside = (xy[nearby] - start) @ t
        active = (abs((xy[nearby] - start) @ n) < max(120, 1.5 * w)) & (inside > -230)
        if (active & (y.ravel()[nearby] >= 0.2)).sum() < 2 or conf < 0.12:
            continue
        pts.append(
            dict(
                start=start,
                t=t,
                width=w,
                ok=both,
                curve=curve,
                confidence=conf,
                normal=boundary,
            )
        )
    return len(cand), pts


def match(z, v, obs):
    records = []
    for a in obs:
        t = a["t"]
        n = perp(t)
        start = a["start"]
        lead = start + t * 280
        ids = np.array(tree.query_ball_point(lead, 455))
        ids = ids[~v.ravel()[ids]]
        dr = xy[ids] - lead
        ids = ids[(abs(dr @ t) < 200) & (abs(dr @ n) < 380)]
        if len(ids) < 5:
            continue
        score = z.ravel()[ids] * np.exp(
            -np.sum((xy[ids] - lead) ** 2, 1) / (2 * 330**2)
        )
        if score.max() < 0.15:
            continue
        j = ids[score.argmax()]
        g = fit(z, ~v, xy[j])
        if g is None:
            continue
        p, gt, gw, both, curve, conf = g
        if gt @ t < 0:
            gt = -gt
        alpha = angle(t, gt)
        if abs(alpha) > 55:
            continue
        slope = (gt @ n) / (gt @ t)
        offset = (p - start) @ n - ((p - start) @ t) * slope
        if abs(offset) > 360 or abs((p - start) @ n) > 360 or conf < 0.12:
            continue
        can_turn = abs(alpha) < 42 and min(a["confidence"], conf) > 0.21
        reliable = a["ok"] and both and min(gw, a["width"]) >= 38 and can_turn
        scale = (
            np.clip(a["width"] / gw, cfg["min_scale"], cfg["max_scale"])
            if reliable
            else 1.0
        )
        records.append(
            dict(
                **a,
                generated=p,
                gt=gt,
                gw=gw,
                offset=offset,
                slope=slope,
                turn=can_turn,
                scale=scale,
                reliable=reliable,
                gcurve=curve,
                weight=np.sqrt(a["confidence"] * conf)
            )
        )
    return records


def shear(d):
    # Physical east and radial spacings, including the MLT seam.
    u = np.diff(d, axis=0) / float(rad[0, 0] - rad[1, 0])
    v = (np.roll(d, -1, 1) - d) / np.maximum(
        rad[:, :, None] * 2 * np.sin(np.pi / 96), 1
    )
    return np.sqrt((u * u).sum(-1).max() + (v * v).sum(-1).max())


def determinant(d):
    def det(z):
        p = np.diff(z, axis=0)
        q = (np.roll(z, -1, 1) - z)[:-1]
        return p[:, :, 0] * q[:, :, 1] - p[:, :, 1] * q[:, :, 0]

    return det(grid + d) / det(grid)


def corners(g):
    radial = np.diff(g, axis=0)
    side = np.roll(g, -1, 1) - g
    return np.stack(
        [
            p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
            for p in (radial, np.roll(radial, -1, 1))
            for q in (side[:-1], side[1:])
        ]
    )


reference = corners(grid)


def check_support(d, previous):
    # Locking the observed pixels can undo the smooth field's orientation bound.
    # Test all four corners of each cell, including the wrap at midnight.
    # Degenerate pole edges remain fixed. Roll unsafe cells back one stage.
    initial = d.copy()
    while True:
        jac = np.divide(
            corners(grid + d),
            reference,
            out=np.ones_like(reference),
            where=abs(reference) > 1e-9,
        )
        bad = ((jac < 0.1) | (jac > 4) | ~np.isfinite(jac)).any(0)
        if not bad.any():
            break
        affected = bad | np.roll(bad, 1, 1)
        reset = np.zeros(d.shape[:2], bool)
        reset[:-1] |= affected
        reset[1:] |= affected
        assert np.any(d[reset] != previous[reset])
        d[reset] = previous[reset]
    assert not np.any(d[-1])
    moved = np.any(d != 0, 2)
    if moved.any():
        coords = (grid + d).reshape(-1, 2)
        assert cKDTree(coords).query(coords[moved.ravel()], k=2)[0][:, 1].min() > 1e-5
    return jac, np.any(initial != d, axis=2)


def warp(z, v, records, stage, previous, prior):
    if not records:
        return (
            z.copy(),
            dict(max_move=0, jmin=1, jmax=1, modified=0, rejected=0, rollback=0),
            previous,
        )
    disp = np.zeros_like(xy)
    weights = np.zeros(len(xy))
    for a in records:
        start = a["start"]
        t = a["t"]
        n = perp(t)
        ids = np.asarray(tree.query_ball_point(start, cfg["reach"]))
        r = xy[ids] - start
        u = r @ t
        w = r @ n
        length = np.linalg.norm(r, axis=1) / cfg["reach"]
        taper = (1 - length**2) ** 2 * np.exp(-0.5 * (w / 315) ** 2)
        delta = np.full_like(u, a["offset"])
        if stage >= 2 and a["turn"]:
            delta = delta + np.clip(u, -180, 260) * a["slope"]
        if stage >= 3:
            delta = delta + w * (1 / a["scale"] - 1)
        scale = taper * a["weight"]
        disp[ids] += (
            scale[:, None]
            * n
            * np.clip(delta, -cfg["max_shift"], cfg["max_shift"])[:, None]
        )
        weights[ids] += scale
    disp = (disp / np.maximum(1, weights[:, None])).reshape(grid.shape)
    disp *= min(1, 0.76 / max(1e-10, shear(disp)))
    jac = determinant(disp)
    assert np.isfinite(jac).all() and jac.min() > 0
    p = grid + disp
    row = (90 - np.rad2deg(np.linalg.norm(p, axis=-1) / R) - lat[0]) / (lat[1] - lat[0])
    col = np.mod(np.arctan2(p[..., 0], -p[..., 1]) * 48 / np.pi, 96)

    def sample(a):
        return map_coordinates(
            np.pad(a, ((0, 0), (1, 1)), mode="wrap"),
            [row, col + 1],
            order=1,
            mode="constant",
            cval=0.0,
        )

    support = sample((~v).astype(float))
    target = (np.linalg.norm(disp, axis=-1) > 1e-6) & ~v
    safe = target & (support >= 0.999999)
    disp[~safe] = 0
    jac, reset = check_support(disp, previous)
    out = z.copy()
    out[safe] = sample(np.where(v, 0.0, z))[safe] / support[safe]
    out[reset] = prior[reset]
    return (
        out,
        dict(
            max_move=np.linalg.norm(disp, axis=-1).max(),
            jmin=jac.min(),
            jmax=jac.max(),
            modified=(out != z).sum() / (~v).sum(),
            rejected=int((target & ~safe).sum()),
            rollback=int(reset.sum()),
        ),
        disp,
    )


def correct(z, visible, v):
    assert np.isfinite(visible[v]).all() and not np.any(visible[~v])
    count, obs = anchors(visible, v)
    matches = match(z, v, obs)
    fields = []
    diagnostics = []
    previous = np.zeros_like(grid)
    for stage in range(1, 4):
        out, d, previous = warp(
            z, v, matches, stage, previous, fields[-1] if fields else z
        )
        assert (
            np.isfinite(out).all()
            and out.min() >= 0
            and np.array_equal(out[v], visible[v])
        )
        d["effective"] = int(np.any(out != z))
        d["increment"] = int(np.any(out != (fields[-1] if fields else z)))
        fields.append(out)
        diagnostics.append(d)
    why = (
        "no bright contact"
        if not count
        else (
            "no outward ridge"
            if not obs
            else (
                "no compatible generated arc"
                if not matches
                else "source support" if not diagnostics[-1]["effective"] else "applied"
            )
        )
    )
    summary = dict(
        detected=count,
        potential=len(obs),
        matched=len(matches),
        turns=sum(a["turn"] for a in matches),
        scales=sum(a["reliable"] for a in matches),
        reason=why,
    )
    return fields, diagnostics, summary, matches
