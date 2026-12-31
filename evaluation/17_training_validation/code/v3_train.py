# V3 训练内验证
# 方法　依配置在验证集计算目标损失和推理指标，按指定指标选择检查点。
# 图件　按配置保存指标与模型，不直接绘图。
# 来源　aurora_v3/train.py
# 此入口会启动训练，请先检查参数与输出目录。

"""Single V3 entry. Smoke mode is bounded and does not run an epoch."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v3/train.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]
__package__ = "aurora_v3"


import argparse
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import load, validate
from .data import prepare
from .io import atomic, digest, locked, require, sha
from .losses import objective
from .models import Diffusion, deterministic, infer


def device(name):
    if name == "auto" or name.startswith("npu"):
        try:
            import torch_npu  # noqa: F401

            if name == "auto":
                name = "npu:0" if torch.npu.is_available() else "cpu"
            if name.startswith("npu"):
                torch.npu.set_device(name)
                # Keep the float32 reference path reproducible across checkpoint loads.
                torch.npu.conv.allow_hf32 = False
                torch.npu.matmul.allow_hf32 = False
                torch.use_deterministic_algorithms(True)
        except ImportError:
            if name != "auto":
                raise
            name = "cpu"
    require(name == "cpu" or name.startswith("npu"), "device")
    return torch.device(name)


def seed_all(seed, dev):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if dev.type == "npu":
        torch.npu.manual_seed_all(seed)


def rng(dev):
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.npu.get_rng_state() if dev.type == "npu" else None,
    )


def restore_rng(state):
    a, b, c, d = state
    random.setstate(a)
    np.random.set_state(b)
    torch.set_rng_state(c)
    if d is not None:
        torch.npu.set_rng_state(d)


def strict(module, weights, label):
    own = module.state_dict()
    matching = [k for k in own if k in weights and own[k].shape == weights[k].shape]
    print(
        label,
        len(matching),
        "/",
        len(own),
        "tensors",
        sum(own[k].numel() for k in matching),
        "/",
        sum(x.numel() for x in own.values()),
        "values",
    )
    module.load_state_dict(weights, strict=True)


def load_file(path):
    # Only trusted training checkpoints, including optimizer and NumPy RNG state.
    return torch.load(path, map_location="cpu", weights_only=False)


def load_inference(path, dev):
    record = load_file(path)
    c = record["config"]
    base = record["base_config"]
    net = (
        Diffusion(c, base)
        if c["experiment"]["stage"] == "diffusion"
        else deterministic(c)
    )
    strict(net, record["model"], "inference")
    return net.to(dev).eval(), base, record["stats"]


def resolve(c):
    if c["experiment"]["stage"] != "diffusion":
        return c
    base = load(c["checkpoint"]["base_config"])
    require(
        base["experiment"]["stage"] == "reconstruction", "deterministic base required"
    )
    require(
        base["data"]["train_years"] == c["data"]["train_years"]
        and base["data"]["validation_years"] == c["data"]["validation_years"],
        "base split",
    )
    return base


def build(c, base, paths=None):
    ck = c["checkpoint"]
    deps = {}
    net = Diffusion(c, base) if base is not c else deterministic(c)
    for key, module in [
        ("geometry", getattr(net, "geometry", None)),
        ("base", getattr(net, "base", None)),
        ("pretrained", net),
    ]:
        path = (paths or {}).get(key, ck[key])
        if not path:
            continue
        require(Path(path).is_file(), "missing " + key + " checkpoint: " + str(path))
        deps[key] = sha(path)
        saved = load_file(path)
        weights = saved.get("model", saved)
        if key == "geometry":
            require(
                saved["config"]["experiment"]["stage"] == "geometry"
                and saved["config"]["model"]["geometry_features"]
                == c["model"]["geometry_features"],
                "P0 feature order",
            )
            weights = {
                k[9:]: v for k, v in weights.items() if k.startswith("geometry.")
            }
        if key == "base" and "config" in saved:
            old = saved["config"]
            require(
                old["model"] == base["model"]
                and old["activity"] == base["activity"]
                and old["data"]["features"] == base["data"]["features"],
                "base interface",
            )
        strict(module, weights, key)
    for key in ck["freeze"]:
        net.get_submodule(key).requires_grad_(False)
    return net, deps


def optimizer(net, c):
    t = c["training"]
    groups = {}
    for name, p in net.named_parameters():
        if p.requires_grad:
            groups.setdefault(name.startswith("geometry."), []).append(p)
    opt = torch.optim.AdamW(
        [
            dict(
                params=ps,
                lr=t["learning_rate"] * (t["geometry_lr_factor"] if geo else 1),
            )
            for geo, ps in groups.items()
        ],
        weight_decay=t["weight_decay"],
    )
    params = [p for g in opt.param_groups for p in g["params"]]
    require(
        len(params) == len(set(params))
        and set(params) == {p for p in net.parameters() if p.requires_grad},
        "optimizer coverage",
    )
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, t["epochs"])
        if t["scheduler"] == "cosine"
        else torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    )
    return opt, sched


def move(item, dev):
    b, y, q, *_ = item
    return {k: v.to(dev) for k, v in b.items()}, y.to(dev), q.to(dev)


def save(path, net, opt, sch, scaler, state, dev):
    record = dict(
        **state,
        model=net.state_dict(),
        optimizer=opt.state_dict(),
        scheduler=sch.state_dict(),
        amp=scaler.state_dict() if scaler else None,
        rng=rng(dev),
    )
    atomic(path, lambda f: torch.save(record, f))


def resume(record, net, opt, sch, scaler, state):
    for k in ["identity", "deps", "stats", "config", "base_config"]:
        require(record[k] == state[k], "resume mismatch " + k)
    strict(net, record["model"], "resume")
    opt.load_state_dict(record["optimizer"])
    sch.load_state_dict(record["scheduler"])
    if scaler:
        scaler.load_state_dict(record["amp"])
    restore_rng(record["rng"])
    state.update({k: record[k] for k in state})


def loader(dataset, t, seed, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=t["batch_size"],
        shuffle=shuffle,
        num_workers=t["workers"],
        generator=torch.Generator().manual_seed(seed),
    )


@torch.no_grad()
def calibrate(net, train, c, dev, smoke):
    from itertools import islice

    net.eval()
    t = c["training"]
    scale = isinstance(net, Diffusion) and net.scale.item() == 0
    if not scale and not t["balance_losses"]:
        return {}
    values = Counter()
    counts = Counter()
    for item in islice(
        loader(train, t, c["experiment"]["seed"], True),
        1 if smoke else t["calibration_batches"],
    ):
        b, y, q = move(item, dev)
        if scale:
            z = torch.log1p(y) - torch.log1p(net.base(b)["flux"])
            values["r"] += (
                ((z.square() * q).flatten(1).sum(1) / q.flatten(1).sum(1)).sum().item()
            )
            counts["r"] += len(y)
        else:
            _, parts = objective(net(b), y, q, b, c, {})
            for k, (v, _, n) in parts.items():
                if n.item():
                    values[k] += v.item()
                    counts[k] += 1
    if scale:
        net.scale.fill_(max(1e-4, (values["r"] / counts["r"]) ** 0.5))
        print("train residual RMS", net.scale.item())
        return {}
    return {k: counts[k] / v for k, v in values.items() if v > 1e-6}


def pass_batches(net, ds, c, dev, state, opt=None, scaler=None, smoke=False):
    train = opt is not None
    t = c["training"]
    seed = c["experiment"]["seed"]
    net.train(train)
    for key in c["checkpoint"]["freeze"]:
        net.get_submodule(key).eval()
    dl = loader(ds, t, seed + ds.epoch, train)
    total = 1 if smoke else len(dl)
    metrics = Counter()
    masks = Counter()
    samples = 0
    if train:
        opt.zero_grad(set_to_none=True)
    for i, item in enumerate(dl):
        b, y, q = move(item, dev)
        n = len(y)
        masks.update(item[3])
        metrics["fallback"] += int(item[4].sum())
        for k, z in zip(["bilateral", "one_sided", "sparse"], item[5].sum(0)):
            metrics[k] += int(z)
        with torch.set_grad_enabled(train):
            from contextlib import nullcontext

            with torch.npu.amp.autocast() if scaler else nullcontext():
                out = net(b, y, q) if isinstance(net, Diffusion) else net(b)
            loss, parts = objective(out, y, q, b, c, state["factors"])
            require(torch.isfinite(loss).item(), "nonfinite loss")
            metrics["loss"] += loss.item() * n
            for k, (v, w, count) in parts.items():
                metrics[k] += v.item() * n
                metrics["weighted_" + k] += w.item() * n
                metrics["count_" + k] += count.item()
            if train:
                accum = 1 if smoke else t["accumulation"]
                div = min(accum, total - (i // accum) * accum)
                (scaler.scale(loss / div) if scaler else loss / div).backward()
                if (i + 1) % accum == 0 or i + 1 == total:
                    if scaler:
                        scaler.unscale_(opt)
                    require(
                        all(
                            p.grad is not None
                            for p in net.parameters()
                            if p.requires_grad
                        ),
                        "disconnected parameter",
                    )
                    norm = torch.nn.utils.clip_grad_norm_(
                        net.parameters(), t["clip"], error_if_nonfinite=True
                    )
                    if scaler:
                        scaler.step(opt)
                        scaler.update()
                    else:
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                    state["global_step"] += 1
                    if smoke:
                        print("gradient norm", norm.item())
            else:
                p = (
                    infer(net, b, c["diffusion"]["validation_draws"], seed + i)["mean"]
                    if isinstance(net, Diffusion)
                    else out["flux"]
                )
                diff = (p - y) * q
                for key, err in [("rmse", diff.square()), ("mae", diff.abs())]:
                    v = err.flatten(1).sum(1) / q.flatten(1).sum(1)
                    metrics[key] += (v.sqrt() if key == "rmse" else v).sum().item()
        samples += n
        if smoke:
            break
    return dict(
        {
            k: v
            if k.startswith("count_")
            or k in ("fallback", "bilateral", "one_sided", "sparse")
            else v / samples
            for k, v in metrics.items()
        },
        mask_counts=dict(masks),
        samples=samples,
    )


def temporary_weights(c, base, folder):
    paths = {}
    for key, src in [
        (
            "geometry",
            load(
                Path(__file__).parent / "configs/experiments/p0_ovation_geometry.yaml"
            ),
        ),
        ("base", base),
    ]:
        if c["checkpoint"][key]:
            path = folder / (key + ".pt")
            torch.save(dict(model=deterministic(src).state_dict(), config=src), path)
            paths[key] = path
            print("SMOKE ONLY random", key)
    return paths


def run(c, dev, folder, smoke=False, dry=False, restart=None):
    base = resolve(c)
    seed_all(c["experiment"]["seed"], dev)
    if smoke:
        c["training"]["batch_size"] = 1
        c["training"]["workers"] = 0
    net, deps = build(c, base, temporary_weights(c, base, folder) if smoke else None)

    def counts(mod):
        return sum(p.numel() for p in mod.parameters())

    print(
        c["experiment"]["name"],
        dev,
        "total",
        counts(net),
        "trainable",
        sum(p.numel() for p in net.parameters() if p.requires_grad),
        {k: counts(v) for k, v in net.named_children()},
        flush=True,
    )
    train, val, identity, stats = prepare(base, smoke or dry)
    if base is not c and not smoke and base["activity"]["mode"] != "none":
        saved = load_file(c["checkpoint"]["base"])
        require(bool(saved.get("stats")), "missing base statistics")
        train.stats = val.stats = stats = saved["stats"]
    net.to(dev)
    t = c["training"]
    require(not t["amp"] or dev.type == "npu", "AMP requires Ascend")
    scaler = torch.npu.amp.GradScaler() if t["amp"] else None
    opt, sch = optimizer(net, c)
    state = dict(
        epoch=0,
        global_step=0,
        best=float("inf"),
        stale=0,
        identity=identity,
        stats=stats,
        deps=deps,
        config=c,
        base_config=base,
        factors={},
    )
    if restart:
        resume(load_file(restart), net, opt, sch, scaler, state)
    if dry:
        net.eval()
        b, y, q = move(next(iter(loader(train, t, 0))), dev)
        with torch.no_grad():
            if isinstance(net, Diffusion):
                if net.scale.item() == 0:
                    net.scale.fill_(1.0)
                out = net(b, y, q)
            else:
                out = net(b)
            loss, _ = objective(out, y, q, b, c, {})
            require(torch.isfinite(loss).item(), "nonfinite dry run")
            print("dry input", b["x"].shape, "output", next(iter(out.values())).shape)
        return
    if not restart:
        state["factors"] = calibrate(net, train, c, dev, smoke)
    if smoke:
        before = {k: p.detach().cpu().clone() for k, p in net.named_parameters()}
        seen = set()
        watched = {
            k: m
            for k, m in net.named_modules()
            if not list(m.children()) and list(m.parameters(recurse=False))
        }
        hooks = [
            m.register_forward_hook(lambda m, a, o, key=k: seen.add(key))
            for k, m in watched.items()
        ]
        result = pass_batches(net, train, c, dev, state, opt, scaler, True)
        require(seen == set(watched), "unused " + str(set(watched) - seen))
        for hook in hooks:
            hook.remove()
        changed = set()
        for k, p in net.named_parameters():
            if not torch.equal(p.detach().cpu(), before[k]):
                require(p.requires_grad, "frozen changed")
                changed.add(k.split(".")[0])
        require(
            changed
            == {k.split(".")[0] for k, p in net.named_parameters() if p.requires_grad},
            "no update " + str(changed),
        )
        print("updated", sorted(changed), "mask", result["mask_counts"])
        net.eval()
        b, _, _ = move(next(iter(loader(train, t, 0))), dev)

        def output():
            return infer(net, b, 2, 123, 2)["members"]

        pred = output()
        require(torch.equal(pred[0][b["k"]], b["known"][b["k"]]), "K changed")
        snapshot = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        sch.step()
        tmp = folder / "latest.pt"
        save(tmp, net, opt, sch, scaler, state, dev)
        with torch.no_grad():
            next(net.parameters()).add_(1)
        opt.state.clear()
        resume(load_file(tmp), net, opt, sch, scaler, state)
        require(
            all(torch.equal(snapshot[k], v.cpu()) for k, v in net.state_dict().items()),
            "restored weights or buffers changed",
        )
        delta = (output() - pred).abs().max().item()
        print("reload max absolute difference", delta)
        require(
            len(opt.state) > 0 and state["global_step"] == 1 and delta <= 1e-5,
            "restore",
        )
        other, _, _ = load_inference(tmp, dev)
        require(
            torch.allclose(infer(other, b, 2, 123, 2)["members"], pred, atol=1e-5),
            "independent reload",
        )
        print(
            "PASS",
            list(pred.shape),
            "peak MB",
            torch.npu.max_memory_allocated() / 2**20 if dev.type == "npu" else "CPU",
            flush=True,
        )
        return
    for epoch in range(state["epoch"], t["epochs"]):
        train.epoch = epoch
        record = dict(
            epoch=epoch + 1, train=pass_batches(net, train, c, dev, state, opt, scaler)
        )
        sch.step()
        state["epoch"] = epoch + 1
        if (epoch + 1) % c["validation"]["interval"] == 0 or epoch + 1 == t["epochs"]:
            record["validation"] = pass_batches(net, val, c, dev, state)
            score = record["validation"][c["validation"]["metric"]]
            require(np.isfinite(score), "invalid validation")
            if score < state["best"]:
                state.update(best=score, stale=0)
                save(folder / "best.pt", net, opt, sch, scaler, state, dev)
            else:
                state["stale"] += 1
        save(folder / "latest.pt", net, opt, sch, scaler, state, dev)
        with (folder / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
        if state["stale"] >= t["patience"]:
            break


def main():

    import yaml

    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--device")
    p.add_argument("--seed", type=int)
    p.add_argument("--resume", type=Path)
    group = p.add_mutually_exclusive_group()
    for mode in ["check-config", "dry-run", "smoke"]:
        group.add_argument("--" + mode, action="store_true")
    args = p.parse_args()
    c = load(args.config)
    if args.seed is not None:
        c["experiment"]["seed"] = args.seed
    if args.device:
        c["runtime"]["device"] = args.device
    validate(c)
    resolve(c)
    if args.check_config:
        print(c["experiment"], digest(c))
        return
    dev = device(c["runtime"]["device"])
    if args.smoke or args.dry_run:
        require(not args.resume, "resume is for the same formal run")
        with tempfile.TemporaryDirectory() as tmp:
            run(c, dev, Path(tmp), args.smoke, args.dry_run)
        return
    root = c["runtime"]["output"]
    require(root and "$" not in root, "set AURORA_RUNS")
    folder = Path(root).resolve() / c["experiment"]["name"]
    require(
        not folder.is_relative_to(Path(__file__).resolve().parents[1]),
        "external run directory required",
    )
    if args.resume:
        require(
            args.resume.resolve() == folder / "latest.pt" and args.resume.is_file(),
            "resume latest of same experiment",
        )
    else:
        for k in ["base", "geometry", "pretrained"]:
            path = c["checkpoint"][k]
            if path:
                require(Path(path).is_file(), "missing checkpoint " + k)
        folder.mkdir(parents=True, exist_ok=False)
    with locked(folder / ".lock"):
        if not args.resume:
            (folder / "resolved.yaml").write_text(yaml.safe_dump(c))
        run(c, dev, folder, restart=args.resume)


if __name__ == "__main__":
    main()
