# V3 有效像素损失
# 方法　对每次过境分别归约有效支持上的误差和结构损失，供训练与验证调用。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v3/losses.py

"""Per-acquisition reductions. Counts are target support, never prediction support."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v3/losses.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]
__package__ = "aurora_v3"


import torch
from torch.nn import functional as F


def moments(f, lat, area):
    mass = f * area
    p = mass / mass.sum(2, keepdim=True).clamp_min(1e-10)
    center = (p * lat).sum(2)
    width = ((p * (lat - center.unsqueeze(2)).square()).sum(2) + 1e-8).sqrt()
    return p, center, width


def terms(out, y, q, b, c):
    weights = c["loss"]
    result = {}

    def add(name, error, mask, w=1):
        if not weights[name]:
            return
        mask = mask.expand_as(error)
        n = mask.flatten(1).sum(1)
        # Ascend preserves integer dtype on clamp_min, truncating epsilon to 0.
        den = (mask.float() * w).flatten(1).sum(1)
        vals = torch.where(mask, error * w, 0.0).flatten(1).sum(1) / den.clamp_min(
            1e-12
        )
        result[name] = ((vals * (n > 0)).sum() / (n > 0).sum().clamp_min(1), n.sum())

    if "v" in out:
        add("diffusion", (out["v"] - out["target"]).square(), q)
        return result
    y = torch.where(q | b["k"], y, 0.0)
    f = out["flux"]
    w = torch.where(y >= 1.0, weights["high_weight"], 1.0)
    if weights["distance_balance"]:
        d = b["support"][:, 1:2] * 40
        bins = [
            (d >= lo) & (d < hi) & q
            for lo, hi in zip([0, 5, 10, 15, 20], [5, 10, 15, 20, 181])
        ]
        w = w * sum(
            a.float() / a.sum((1, 2, 3), keepdim=True).clamp_min(1) for a in bins
        )
    add("log_flux", (out.get("log", torch.log1p(f)) - torch.log1p(y)).square(), q, w)
    err = f - y
    val = {
        "huber": lambda: F.smooth_l1_loss(f, y, reduction="none"),
        "mae": err.abs,
        "mse": err.square,
    }
    add("physical_flux", val[weights["physical_kind"]](), q, w)
    if "mu" in out:
        add(
            "occurrence",
            F.binary_cross_entropy_with_logits(
                out["logit"], (y > 0).float(), reduction="none"
            ),
            q,
        )
        add("positive", (out["mu"] - y).square(), q & (y > 0))
        if "exceed" in out:
            targets = torch.cat([y > x for x in [0.2, 0.5, 1.0]], 1).float()
            add(
                "exceedance",
                F.binary_cross_entropy(
                    out["exceed"].clamp(1e-6, 1 - 1e-6), targets, reduction="none"
                ),
                q,
            )
    s = q | b["k"]
    if weights["edge"]:
        a = s[:, :, 1:] & s[:, :, :-1] & (q[:, :, 1:] | q[:, :, :-1])
        m = s & torch.roll(s, -1, 3) & (q | torch.roll(q, -1, 3))
        edges = torch.cat(
            [
                (err[:, :, 1:] - err[:, :, :-1]).flatten(1),
                (torch.roll(err, -1, 3) - err).flatten(1),
            ],
            1,
        )
        add(
            "edge",
            F.smooth_l1_loss(edges, torch.zeros_like(edges), reduction="none"),
            torch.cat([a.flatten(1), m.flatten(1)], 1),
        )
    lat = torch.linspace(50, 90, 80, device=f.device).view(1, 1, 80, 1)
    area = torch.cos(lat * (3.141592653589793 / 180)).clamp_min(0)
    if weights["regional"]:
        # Area-integrated error per unit solid angle on actual supervised support
        add(
            "regional",
            (
                (err * q * area).sum((2, 3)) / (q * area).sum((2, 3)).clamp_min(1e-8)
            ).abs(),
            q.any(2).any(2),
        )
    if any(weights[k] for k in ["profile", "center", "trend", "width"]):
        band = slice(20, 60)
        ref = y[:, :, band]
        pred = f[:, :, band]
        ok = (
            s[:, :, band].all(2)
            & q[:, :, band].any(2)
            & (ref.amax(2) >= c["data"]["threshold"])
        )
        p, z, width = moments(pred, lat[:, :, band], area[:, :, band])
        t, r, tw = moments(ref, lat[:, :, band], area[:, :, band])
        add("profile", (p - t).cumsum(2).abs().sum(2) * (40 / 79), ok)
        add("center", (z - r).abs(), ok)
        add("width", (width - tw).abs(), ok)
        continuous = ok
        for i in range(1, 5):
            continuous = continuous & torch.roll(ok, -i, -1)
        add("trend", (torch.roll(z - r, -4, -1) - (z - r)).abs(), continuous)
    return result


def objective(out, y, q, b, c, factors):
    parts = terms(out, y, q, b, c)
    values = {
        k: (v, v * c["loss"][k] * factors.get(k, 1.0), n) for k, (v, n) in parts.items()
    }
    return sum(z[1] for z in values.values()), values
