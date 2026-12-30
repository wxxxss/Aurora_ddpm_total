"""Bounded latitude remapping from jointly observed and independently generated overlap."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from boundary_data import lat, mlt, b, ll, tt, xyz, cycle, neighbours, cfg

ac = cfg["alignment"]
floor = 1e-5


def profile(x, p, ii):
    return [
        np.dot(x, lat[ii]) / p,
        np.sqrt(np.dot(x, (lat[ii] - np.dot(x, lat[ii]) / p) ** 2) / p),
    ]


def peak_check(x):
    a = gaussian_filter1d(x, 1)
    peak = a.argmax()
    peaks = find_peaks(a, prominence=0.25 * a[peak], distance=4)[0]
    return (
        a[0] < 0.5 * a[peak]
        and a[-1] < 0.5 * a[peak]
        and 2 <= peak < len(a) - 2
        and len(peaks) == 1
    )


def anchor_fields(y, z, overlap):
    out = []
    for j in np.flatnonzero(overlap.any(0)):
        ids = np.flatnonzero(overlap[:, j] & b)
        runs = np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1)
        for ii in sorted(runs, key=len, reverse=True):
            if len(ii) < ac["min_rows"]:
                break
            a, k = y[ii, j], z[ii, j]
            if a.max() < ac["min_peak"] or k.max() < ac["min_peak"]:
                continue
            if not peak_check(a) or not peak_check(k):
                continue
            u, w = profile(a, a.sum(), ii)
            f, g = profile(k, k.sum(), ii)
            if abs(u - f) > 6 or min(w, g) < 0.2:
                continue
            out.append(
                (
                    j,
                    u,
                    f,
                    np.clip(u - f, -ac["shift_deg"], ac["shift_deg"]),
                    np.log(np.clip(w / g, *ac["scale"])),
                    np.clip(np.log1p(a.max()) - np.log1p(k.max()), *np.log(ac["gain"])),
                )
            )
            break
    return np.array(out).reshape(-1, 6)


def field(y, z, v, known, c):
    overlap = v & ~known
    a = anchor_fields(y, z, overlap)
    if not len(a):
        return (
            [z.copy() for _ in range(4)],
            {},
            dict(anchors=0, mutated=0, directions=0),
        )
    ids = a[:, 0].astype(int)
    delta = cycle(tt[..., None] - mlt[ids])
    distlat = abs(ll[..., None] - a[:, 2])
    if np.isfinite(c):
        d = abs(delta)
        sig = ac["length_hours"]
    else:
        la = np.deg2rad(a[:, 2])
        theta = mlt[ids] * np.pi / 12
        anchor = np.stack(
            [np.cos(la) * np.cos(theta), np.cos(la) * np.sin(theta), np.sin(la)], -1
        )
        d = cfg["mask"]["earth_km"] * np.arccos(np.clip(xyz @ anchor.T, -1, 1))
        sig = ac["length_km"]
    # Compact taper prevents remote shifts and separates distinct latitude bands.
    w = (
        np.exp(-d / sig)
        * np.maximum(1 - d / (3 * sig), 0)
        * np.exp(-((distlat / 4) ** 2))
    )
    strength = w.max(-1)
    weight = w / np.maximum(w.sum(-1, keepdims=True), floor)
    move = (weight @ a[:, 3]) * strength
    stretch = (weight @ a[:, 4]) * strength
    amp = (weight @ a[:, 5]) * strength
    slope = np.zeros(len(a))
    n_slope = 0
    for j, t in enumerate(ids):
        xx = cycle(mlt[ids] - mlt[t])
        ok = (abs(xx) <= 0.76) & (abs(a[:, 2] - a[j, 2]) <= 3)
        x = xx[ok]
        if len(x) < 3 or np.ptp(x) < 0.49:
            continue
        m = np.polyfit(x, a[ok, 3], 1)[0]
        slope[j] = np.clip(
            m, -ac["max_slope_deg_per_hour"], ac["max_slope_deg_per_hour"]
        )
        n_slope += 1
    directional = np.sum(weight * np.clip(delta, -1, 1) * slope, axis=-1) * strength
    gen = weight @ a[:, 2]
    results = []
    params = {}
    shifts = [
        move,
        move,
        np.clip(move + directional, -ac["shift_deg"], ac["shift_deg"]),
    ]
    for i, shift in enumerate(shifts, 1):
        coords = gen + (ll - gen - shift) / np.exp(stretch) if i > 1 else ll - shift
        coords = np.where(strength > floor, coords, ll)
        # Damp the nonlinear displacement per column until the entire map is monotonic.
        step = lat[1] - lat[0]
        worst = np.min(np.diff(coords - ll, axis=0), axis=0)
        factor = np.clip(0.75 * step / np.maximum(-worst, floor), 0, 1)
        coords = ll + (coords - ll) * factor
        assert (np.diff(coords, axis=0) > 0).all()
        ix = (coords - lat[0]) / step
        lo = np.clip(np.floor(ix).astype(int), 0, 78)
        hi = lo + 1
        frac = np.clip(ix - lo, 0, 1)
        col = np.arange(len(mlt))
        valid = (coords >= lat[0]) & (coords <= lat[-1]) & ~v
        valid &= ~(known[lo, col] & (frac < 1 - 1e-10)) & ~(
            known[hi, col] & (frac > 1e-10)
        )
        zz = np.where(valid, (1 - frac) * z[lo, col] + frac * z[hi, col], z)
        results.append(zz)
        params["map" + str(i)] = np.where(valid, coords, ll).astype("f")
        if i == 3:
            params["active"] = valid & (abs(coords - ll) > 1e-5)
    results.append(
        np.where(~v, np.expm1(np.maximum(np.log1p(results[-1]) + amp, 0)), results[-1])
    )
    params.update(anchor=a, slope=slope, gain=amp.astype("f"))
    return (
        results,
        params,
        dict(anchors=len(a), mutated=params["active"].sum(), directions=n_slope),
    )


def fill(y, v, z):
    return np.where(v, y, z)


def transition(y, v, z):
    d, i = neighbours(v)
    obs = np.where(v, y, 0).ravel()[i]
    frac = 0.5 * np.exp(-d / 150)
    return fill(y, v, (1 - frac) * z + frac * obs)
