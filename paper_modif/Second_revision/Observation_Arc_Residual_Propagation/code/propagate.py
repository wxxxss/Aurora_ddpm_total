"""One-sided background and finite, explicitly attenuated signed flux transport."""

import pickle
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from boundary_data import neighbours
from ridges import xy, area, tree, anchors, latmap, perp, rad
from archive import np, pd, cfg, tasks, load, out, result, seeds, utc, transition

A = area.ravel()


def directions(y, v, p):
    _, ridges = anchors(y, v)
    points = xy[p]
    conf = np.zeros(len(p))
    width = np.full(len(p), cfg["normal"], float)
    valid = np.zeros(len(p), bool)
    t = np.zeros_like(points)
    for a in ridges:
        tangent = a["t"]
        normal = perp(tangent)
        offsets = points - a["start"]
        axial = offsets @ tangent
        transverse = offsets @ normal
        near = (abs(axial) < 250) & (abs(transverse) < min(390, 2.5 * a["width"] + 80))
        score = a["confidence"] * np.exp(
            -abs(a["curve"]) * 180 - 0.5 * (axial / 235) ** 2
        )
        # Incompatible competing axes reduce confidence.
        conflict = near & (conf > 0) & (abs(t @ tangent) < 0.7)
        conf[conflict] *= 0.5
        score[conflict] *= 0.5
        ok = near & (score > conf) & (score > 0.15)
        t[ok] = tangent
        conf[ok] = score[ok]
        # Project the radial and azimuthal sampling intervals onto the arc normal.
        er = a["start"] / np.linalg.norm(a["start"])
        resolution = np.hypot(
            56.3 * (normal @ er),
            np.linalg.norm(a["start"]) * np.pi / 48 * (normal @ perp(er)),
        )
        valid[ok] = a["ok"] and a["width"] >= max(40, resolution * 0.75)
        width[ok] = (
            np.clip(1.15 * a["width"], *cfg["width_limits"])
            if valid[ok].any()
            else cfg["normal"]
        )
    return t, conf, width, valid, ridges


def kernels(visible, v):
    seen = v.ravel()
    dist = neighbours(~v)[0].ravel()
    candidate = np.flatnonzero(
        seen
        & (dist <= cfg["anchor_depth"])
        & (latmap >= cfg["min_lat"])
        & (latmap <= cfg["max_lat"])
    )
    p = []
    source = []
    weights = []
    peak = []
    limits = []
    radius = []
    support = []
    for a in candidate:
        ids = np.asarray(tree.query_ball_point(xy[a], cfg["background_radius"]))
        gen = ids[~seen[ids]]
        if len(gen) < cfg["minimum_support"]:
            continue
        r = xy[gen] - xy[a]
        if np.linalg.svd(r - r.mean(0), compute_uv=False)[1] / np.sqrt(len(gen)) < 32:
            continue
        d = np.linalg.norm(r, axis=1)
        if d.min() > 190:
            continue
        u = A[gen] * np.exp(-0.5 * (d / cfg["background_scale"]) ** 2)
        u /= u.sum()
        val = visible.ravel()[ids[seen[ids]]]
        peak.append(val.max())
        limits.append(max(1, np.quantile(val, 0.9)))
        radius.append(d @ u)
        support.append(min(1, 1 / (7 * (u @ u))) * np.exp(-0.5 * (d.min() / 260) ** 2))
        p.append(a)
        source.append(gen)
        weights.append(u)
    p = np.array(p, int)
    if not len(p):
        return
    t, conf, width, resolved, arcs = directions(visible, v, p)
    # Enumerate forward paths in physical space. Once a ray leaves V it cannot re-enter.
    links = cKDTree(xy[p]).sparse_distance_matrix(
        tree, cfg["reach"], output_type="coo_matrix"
    )
    j, i = links.row, links.col
    keep = ~seen[i] & (latmap[i] < 89.99)
    j, i = j[keep], i[keep]
    delta = xy[i] - xy[p[j]]
    length = np.linalg.norm(delta, axis=1)
    along = (t[j] * delta).sum(1)
    cross = delta[:, 1] * t[j, 0] - delta[:, 0] * t[j, 1]
    # Sign the perpendicular axis toward the local gap before the rotation test.
    sign = np.sign(np.bincount(j, weights=cross * (length <= 330), minlength=len(p)))
    rot = cross * np.where(sign[j] < 0, -1, 1)
    allowed = np.ones(len(i), bool)
    left = np.zeros(len(i), bool)
    for f in np.arange(1, 16) / 16:
        coords = xy[p[j]] + delta * f
        index = tree.query(coords)[1]
        obs = seen[index]
        allowed &= ~(left & obs)
        left |= ~obs
    j, i, length, along, cross, rot = [
        z[allowed] for z in (j, i, length, along, cross, rot)
    ]
    rel = np.array(support) * np.where(visible.ravel()[p] == 0, cfg["zero_weight"], 1.0)
    lp, ln = cfg["parallel"], cfg["normal"]
    taper = (1 - (length / cfg["reach"]) ** 2) ** 2
    iso = np.exp(-0.5 * length**2 / (lp * ln))

    def directed(u, w, s):
        return (u > 0) * np.exp(-0.5 * ((u / lp) ** 2 + (w / s) ** 2))

    forward = directed(along, cross, ln)
    rotated = directed(rot, along, ln)
    narrow = directed(along, cross, width[j])
    mix = conf[j]
    mats = {}
    for name, k in [
        ("R1", iso),
        ("R2", forward),
        ("R2-rotated", rotated),
        ("R3", narrow),
    ]:
        kernel = (iso + (k - iso) * mix) * taper
        # Keep confidence outside the normalized weights as well.
        w = rel[j] * kernel
        envelope = np.zeros(len(xy))
        np.maximum.at(envelope, i, w)
        density = w * A[p[j]]
        den = np.bincount(i, weights=density, minlength=len(xy))
        values = cfg["gain"] * envelope[i] * density / np.maximum(den[i], 1.0e-12)
        mats[name] = csr_matrix((values, (i, j)), shape=(len(xy), len(p)))
    max_seen = np.zeros(len(xy))
    np.maximum.at(max_seen, i, np.array(peak)[j])

    def mass(k):
        return (k * taper * A[i] * A[p[j]] * mix).sum() / max(1.0, (A[p] * conf).sum())

    info = dict(
        candidates=len(candidate),
        points=p,
        confidence=conf,
        axes=t,
        width=width,
        resolved=resolved,
        rel=rel,
        distances=radius,
        iso_mass=mass(iso),
        forward_mass=mass(forward),
        rotated_mass=mass(rotated),
        arcs=arcs,
    )
    return source, weights, np.array(limits), mats, max_seen, info


def run(raw, v, backgrounds):
    visible = np.where(v, raw, 0.0)
    plan = kernels(visible, v)
    predictions = {}
    details = {}
    for label, g in backgrounds.items():
        z = np.where(v, visible, g).astype(float)
        if plan is None:
            predictions[label] = {h: z.copy() for h in ["R1", "R2", "R2-rotated", "R3"]}
            details[label] = {}
            continue
        source, weights, limits, mats, ceiling, info = plan
        p = info["points"]
        gen = z.ravel()
        bg = np.array([gen[idx] @ u for idx, u in zip(source, weights)])
        bound = np.maximum(limits, [gen[idx].max() for idx in source])
        raw_res = visible.ravel()[p] - bg
        residual = np.clip(raw_res, -bound, bound)
        predictions[label] = {}
        for mode, matrix in mats.items():
            change = matrix @ residual
            change = np.clip(change, -0.80 * gen, np.maximum(0, ceiling - gen))
            predictions[label][mode] = (gen + change).reshape(v.shape)
        details[label] = dict(background=bg, residual=residual, raw=raw_res)
    predictions["O", 0]["B2"] = transition(visible, v, backgrounds["O", 0])
    return predictions, details, info if plan is not None else {}


def case(job):
    y, v, q, c, t, pred, _ = load(job)
    initial = v.copy()
    backgrounds = {key: a["M0"] for key, a in pred.items()}
    backgrounds["O", 0] = pred["C", 0]["O"]
    data = run(y, v, backgrounds)
    if q.any():
        rng = np.random.default_rng(9013)
        for val in (rng.uniform(0, 20, q.sum()), 99999.0):
            changed = y.copy()
            changed[q] = val
            replay = run(changed, v, backgrounds)
            assert pickle.dumps(data, 5) == pickle.dumps(replay, 5)
    assert np.array_equal(initial, v)
    predictions, details, info = data
    far = neighbours(v)[0] > cfg["reach"] + 0.01
    for key, fields in predictions.items():
        for h, f in fields.items():
            assert np.array_equal(f[v], y[v]) and np.isfinite(f).all() and f.min() >= 0
            if h != "B2":
                assert np.array_equal(f[far], backgrounds[key][far])
    pd.to_pickle(data, result(job))
    return (job, len(info.get("points", [])), len(info.get("arcs", [])))


if __name__ == "__main__":
    assert np.allclose(
        np.linalg.norm(
            xy.reshape(80, 96, 2)[:, 0] - xy.reshape(80, 96, 2)[:, -1], axis=1
        ),
        2 * rad[:, 0] * np.sin(np.pi / 96),
    )
    with Pool(7) as pool:
        for j, record in enumerate(pool.imap_unordered(case, tasks())):
            if record[0][1] == "natural" or j % 20 == 0:
                print(j, record, flush=True)
    print("PASS", len(tasks()))
