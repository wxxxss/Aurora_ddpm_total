"""Strict, inherited YAML. All remaining paths are relative to the launch directory."""

import math
import os
from pathlib import Path

import yaml

from .io import FIELDS, SOLAR, TRAIN, VAL, require

BASE = Path(__file__).parent / "configs/base.yaml"
FEATURES = [
    "flux",
    "known",
    "lat",
    "sin",
    "cos",
    "distance",
    "coverage",
    "time",
    "time_valid",
]
GEO = ["profile", "center", "width", "offset", "trend", "valid"]


def merge(dst, src):
    require(isinstance(src, dict), "expected mapping")
    for k, v in src.items():
        require(k in dst, "unknown option " + str(k))
        old = dst[k]
        if isinstance(old, dict):
            merge(old, v)
        else:
            require(
                type(v) is type(old) or type(old) is float and type(v) is int,
                "wrong type " + k,
            )
            if type(old) is float:
                require(math.isfinite(v), "finite " + k)
            dst[k] = float(v) if type(old) is float else v
    return dst


def load(path, seen=()):
    path = Path(path).resolve()
    require(path not in seen, "inheritance cycle")
    raw = yaml.safe_load(path.read_text(encoding="utf8"))
    parent = raw.pop("extends", None)
    base = (
        load(path.parent / parent, seen + (path,))
        if parent
        else yaml.safe_load(BASE.read_text())
    )
    c = merge(base, raw)
    for section in ["data", "checkpoint", "runtime"]:
        for k, v in c[section].items():
            if isinstance(v, str):
                c[section][k] = os.path.expandvars(os.path.expanduser(v))
    if "base_config" in raw.get("checkpoint", {}) and c["checkpoint"]["base_config"]:
        c["checkpoint"]["base_config"] = str(
            (path.parent / c["checkpoint"]["base_config"]).resolve()
        )
    if not seen:
        validate(c)
    return c


def validate(c):
    d, m, a, loss, t, b, z = [
        c[k]
        for k in [
            "data",
            "model",
            "activity",
            "loss",
            "training",
            "checkpoint",
            "diffusion",
        ]
    ]
    stage = c["experiment"]["stage"]
    name = c["experiment"]["name"]
    require(
        name
        and name not in [".", ".."]
        and Path(name).name == name
        and c["experiment"]["seed"] >= 0,
        "experiment",
    )
    require(stage in ["geometry", "reconstruction", "diffusion"], "stage")
    for key, years in [("train_years", TRAIN), ("validation_years", VAL)]:
        x = d[key]
        require(
            x and set(x) <= set(years) and len(set(x)) == len(x), "development split"
        )
    h = d["masking"]
    w = h["widths"]
    v = h["weights"]
    require(
        h["kind"] in ["local", "full", "v2"]
        and (h["center"] == -1 or 0 <= h["center"] < 24)
        and h["minimum"] > 0,
        "mask",
    )
    require(
        w
        and set(w) <= {1, 2, 4, 6, 8, 12, "irregular", "orbit", "multi"}
        and len(w) == len(v) == len(set(w))
        and all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in v)
        and sum(v) > 0,
        "mask weights",
    )
    for f, allowed in [
        (d["features"], FEATURES),
        (m["geometry_features"], GEO),
        (a["fields"], FIELDS),
    ]:
        require(f and len(set(f)) == len(f) and set(f) <= set(allowed), "feature list")
    require(
        {"known", "flux"} <= set(d["features"])
        and ("time" in d["features"]) == ("time_valid" in d["features"]),
        "input",
    )
    require(
        2 <= len(m["channels"]) <= 5
        and all(type(x) is int and x > 0 and x % 8 == 0 for x in m["channels"]),
        "channels",
    )
    require(
        m["attention"] in ["none", "self", "cross"]
        and (m["attention"] == "none" or len(m["channels"]) >= 3),
        "attention scale",
    )
    require(
        m["geometry"] in ["none", "known", "matched"]
        and m["fusion"] in ["observation_only", "concatenation", "gated_fusion"],
        "fusion",
    )
    require(
        (m["geometry"] == "none") == (m["fusion"] == "observation_only"),
        "geometry fusion dependency",
    )
    require(
        m["block"] in ["v2", "residual", "plain"]
        and m["heads"] in ["single", "positive"],
        "model",
    )
    if m["block"] == "v2":
        require(
            d["features"] == FEATURES[:5]
            and h["kind"] == "v2"
            and w == [1, 2, 4]
            and m["channels"] == [32, 64, 128, 256]
            and m["heads"] == "single"
            and m["geometry"] == "none"
            and m["attention"] == "none"
            and not m["context"]
            and a["mode"] == "none",
            "V2 compatibility",
        )
    require(
        a["mode"] in ["none", "mean", "history"]
        and (a["mode"] != "mean" or a["fields"] == SOLAR)
        and a["minutes"] > 0
        and a["minutes"] % 5 == 0
        and a["points"] > 0
        and 0 <= a["dropout"] < 1,
        "activity",
    )
    require(
        all(v >= 0 for k, v in loss.items() if k != "physical_kind")
        and loss["physical_kind"] in ["mse", "mae", "huber"]
        and loss["high_weight"] > 0
        and d["threshold"] > 0,
        "loss range",
    )
    require(
        all(
            t[k] > 0
            for k in [
                "epochs",
                "batch_size",
                "learning_rate",
                "geometry_lr_factor",
                "accumulation",
                "calibration_batches",
                "clip",
                "patience",
            ]
        )
        and t["workers"] >= 0
        and t["weight_decay"] >= 0
        and t["scheduler"] in ["cosine", "constant"],
        "training",
    )
    require(
        c["validation"]["metric"] in ["rmse", "mae", "loss"]
        and c["validation"]["interval"] > 0,
        "validation",
    )
    require(
        z["scale"] >= 0
        and 0 < z["sampling_steps"] <= z["steps"]
        and min(z["validation_draws"], z["inference_draws"]) > 0,
        "diffusion",
    )
    require(all(isinstance(x, str) and x for x in b["freeze"]), "freeze list")
    require(
        (stage == "diffusion")
        == bool(loss["diffusion"])
        == bool(b["base"])
        == bool(b["base_config"]),
        "diffusion dependencies",
    )
    if stage == "geometry":
        require(
            m["geometry"] == "known" and loss["profile"] and a["mode"] == "none",
            "P0 known geometry only",
        )
    if stage == "diffusion":
        require(
            m["geometry"] == "none"
            and not m["context"]
            and m["attention"] == "none"
            and m["block"] == "residual"
            and m["heads"] == "single"
            and not m["exceedance"]
            and a["mode"] == "none",
            "configure optional base conditioning in base_config",
        )
        require(
            not b["pretrained"] and not b["geometry"],
            "use resume for full diffusion state",
        )
        require(
            "base" in b["freeze"], "deterministic base must be frozen in this protocol"
        )
        require(
            not t["balance_losses"]
            and not loss["distance_balance"]
            and loss["high_weight"] == 1.0,
            "diffusion uses unweighted query v loss",
        )
        require(
            not any(
                loss[k]
                for k in [
                    "log_flux",
                    "physical_flux",
                    "edge",
                    "profile",
                    "center",
                    "width",
                    "trend",
                    "regional",
                    "occurrence",
                    "positive",
                    "exceedance",
                ]
            ),
            "disable deterministic losses",
        )
    else:
        require(
            (m["heads"] == "positive")
            == bool(loss["positive"])
            == bool(loss["occurrence"])
            and m["exceedance"] == bool(loss["exceedance"])
            and (not m["exceedance"] or m["heads"] == "positive"),
            "head losses",
        )
        require(
            any(
                loss[k]
                for k in [
                    "log_flux",
                    "physical_flux",
                    "positive",
                    "profile",
                    "center",
                    "width",
                    "trend",
                    "regional",
                    "edge",
                ]
            ),
            "empty loss",
        )
    require(
        not b["geometry"] or (m["geometry"] != "none" and not b["pretrained"]),
        "ambiguous geometry initialization",
    )
    if stage == "reconstruction" and m["geometry"] == "known":
        require(
            b["geometry"] or b["pretrained"],
            "geometry transfer needs P0 or complete model",
        )
    if stage == "geometry":
        require("orbit" not in h["widths"], "orbit mask needs an SSUSI catalog")
    if h["kind"] == "v2":
        require(w == [1, 2, 4], "V2 fixed holdouts only")
    if loss["distance_balance"] or loss["high_weight"] != 1:
        require(loss["log_flux"] or loss["physical_flux"], "pixel loss required")
