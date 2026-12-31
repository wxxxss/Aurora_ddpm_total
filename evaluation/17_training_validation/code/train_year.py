# 年度 OVATION 训练验证
# 方法　读取按年份固定的样本清单，在年度训练之外的验证集上计算噪声预测误差。
# 图件　每轮记录 train_loss 与 val_loss，不直接绘图。
# 来源　train_year.py
# 此入口会启动训练，请先检查参数与输出目录。

"""Train one annual OVATION model with the repository's original FP32 steps."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'train_year.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]


import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from aurora_v3.io import atomic, locked, require
from prepare_years import YEARS, bounds
from train import PROTOCOL, build_model, device, load_file, pass_batches, seed_all


class YearPairs(torch.utils.data.IterableDataset):
    def __init__(self, folder, meta, training):
        self.training = training
        self.norm = meta["norm"]
        self.seed, self.epoch = meta["seed"], 0
        year = meta["year"]
        name = "train" if training else "val"
        self.ids = np.load(folder / f"{name}_{year}.npy")
        self.x = np.load(folder / "log_flux.npy", mmap_mode="r")
        self.w = np.load(folder / "solar.npy", mmap_mode="r")
        self.t = np.load(folder / "ticks.npy", mmap_mode="r")
        ticks = self.t[self.ids]
        require(
            len(np.unique(ticks))
            == len(ticks)
            == self.norm["train" if training else "validation"],
            "sample count",
        )
        require((ticks > 0).all(), "invalid timestamp")
        for y in YEARS:
            lo, hi = bounds(y)
            inside = (ticks >= lo) & (ticks < hi)
            require(
                inside.all() if training and y == year else not inside.any(),
                "year leak",
            )

    def __iter__(self):
        ids = self.ids
        if self.training:
            ids = np.random.default_rng([self.seed, self.epoch]).permutation(ids)
        a, w = self.norm["aurora"], self.norm["omni"]
        low, span = np.asarray(w["min"], dtype="f"), np.asarray(w["range"], dtype="f")
        for start in range(0, len(ids), 256):
            ix = ids[start : start + 256]
            x = (self.x[ix] - a["min"]) / a["range"]
            cond = (self.w[ix] - low) / span
            yield from zip(
                torch.from_numpy(x[:, None]),
                torch.from_numpy(cond),
                self.t[ix].tolist(),
            )


def run(args):
    meta = json.loads((args.cache / f"{args.year}.json").read_text())
    require(meta["year"] == args.year, "wrong split")
    train = YearPairs(args.cache, meta, True)
    val = YearPairs(args.cache, meta, False)
    args.seed = meta["seed"]
    args.workers, args.smoke = 0, False
    settings = dict(
        **meta,
        protocol=PROTOCOL,
        mode=args.mode,
        batch_size=args.batch_size,
        accumulation=args.accumulation,
        workers=args.workers,
        lr=args.lr,
        precision="fp32",
    )
    latest = args.output / "latest.pt"
    if not args.resume:
        require(
            not latest.exists() and not (args.output / "best.pt").exists(),
            "existing run",
        )
    dev = device("npu:0")
    seed_all(args.seed, dev)
    model = build_model(args.mode, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=10, T_mult=2, eta_min=1e-6
    )
    first, best = 0, float("inf")
    if args.resume:
        state = load_file(latest)
        require(all(state[k] == v for k, v in settings.items()), "incompatible run")
        model.load_state_dict(state["model_state_dict"])
        opt.load_state_dict(state["optimizer_state_dict"])
        sched.load_state_dict(state["scheduler_state_dict"])
        first, best = state["epoch"] + 1, state["best_val_loss"]
        del state
    steps = math.ceil(len(train.ids) / (args.batch_size * args.accumulation))
    print(
        os.getpid(),
        args.year,
        args.mode,
        dev,
        "train",
        len(train.ids),
        "validation",
        len(val.ids),
        flush=True,
    )

    def progress(*unused):
        nonlocal step
        step += 1
        if step in (1, 10, steps) or step % 100 == 0:
            torch.npu.synchronize()
            print(
                time.strftime("%F %T"),
                "epoch",
                epoch + 1,
                "update",
                step,
                "/",
                steps,
                flush=True,
            )

    opt.register_step_post_hook(progress)
    for epoch in range(first, args.epochs):
        step = 0
        train.epoch = epoch
        seed_all(args.seed + epoch, dev)
        loss = pass_batches(model, train, args, dev, opt)
        require(step == steps, "update count")
        sched.step()
        seed_all(args.seed + 1000000, dev)
        score = pass_batches(model, val, args, dev)
        improved = score < best
        best = min(score, best)
        state = dict(
            **settings,
            epoch=epoch,
            train_loss=loss,
            val_loss=score,
            best_val_loss=best,
            model_state_dict=model.state_dict(),
            optimizer_state_dict=opt.state_dict(),
            scheduler_state_dict=sched.state_dict(),
        )
        atomic(latest, lambda f, s=state: torch.save(s, f))
        if improved:
            atomic(args.output / "best.pt", lambda f, s=state: torch.save(s, f))
        print("epoch", epoch + 1, "train_loss", loss, "val_loss", score, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--year", type=int, choices=YEARS, required=True)
    p.add_argument("--mode", choices=("conditional", "unconditional"), required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--accumulation", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.output.mkdir(exist_ok=args.resume)
    with locked(args.output / ".lock"):
        run(args)
