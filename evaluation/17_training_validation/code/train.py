# OVATION 条件与无条件训练验证
# 方法　按 UTC 分隔训练和验证集，固定验证加噪种子，按噪声预测均方误差选择权重。
# 图件　写入训练日志和检查点，不直接绘图。
# 来源　train.py
# 此入口会启动训练，请先检查参数与输出目录。

"""Train either original DDPM prior with the shared OVATION protocol."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'train.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]


import argparse
import math
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from aurora_v3.io import atomic, locked, require
from aurora_v3.train import device, load_file, seed_all
from data.ovation_pairs import OvationRun, Pairs
from models.ovation_ddpm import OvationDDPM
from models.ovation_unet import OvationUNet

PROTOCOL = "ovation-mlt-film-v1"


def build_model(mode, dev):
    require(mode in ("conditional", "unconditional"), "unknown model")
    return OvationDDPM(OvationUNet(mode == "conditional")).to(dev)


def load_inference(path, dev):
    """Load an OVATION retraining checkpoint together with its normalization."""
    state = load_file(path)
    require(state.get("protocol") == PROTOCOL, "wrong checkpoint protocol")
    model = build_model(state["mode"], dev)
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.eval(), state["norm"]


def pass_batches(model, dataset, args, dev, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        generator=torch.Generator().manual_seed(args.seed + dataset.epoch),
    )
    total = 0.0
    count = pending = 0
    if training:
        optimizer.zero_grad(set_to_none=True)

    def update(samples):
        for p in model.parameters():
            require(p.grad is not None, "disconnected trainable parameter")
            p.grad.div_(samples)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    with torch.set_grad_enabled(training):
        for i, (flux, wind, _) in enumerate(loader):
            x = flux.to(dev)
            cond = wind.to(dev) if model.generator.conditional else None
            t = torch.randint(model.num_train_timesteps, (len(x),), device=dev)
            noisy, eps = model.add_noise(x, t)
            loss = F.mse_loss(model(noisy, t, cond), eps)
            value = loss.item()
            require(math.isfinite(value), "nonfinite loss")
            total += value * len(x)
            count += len(x)
            if training:
                (loss * len(x)).backward()
                pending += len(x)
                if (i + 1) % args.accumulation == 0:
                    update(pending)
                    pending = 0
            if args.smoke:
                break
    if pending:
        update(pending)
    require(count > 0, "no valid samples")
    if not args.smoke:
        require(
            count == dataset.norm["train" if training else "validation"],
            "sample count changed",
        )
    return total / count


def smoke_sample(model, validation, dev, seed):
    x, wind, tick = next(iter(validation))
    x = x[None].to(dev)
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[..., :12] = mask[..., -12:] = False
    input_flux = torch.where(mask, x, float("nan"))
    cond = wind[None].to(dev) if model.generator.conditional else None
    seed_all(seed, dev)
    pred = model.eval().sample(input_flux, mask, cond, num_inference_steps=6, j=2, r=2)
    require(torch.equal(pred[mask], x[mask]), "known flux changed")
    print("smoke UTC seconds", tick, "output", tuple(pred.shape))
    return pred.cpu()


def run(args, folder):
    dev = device(args.device)
    data = OvationRun(args.data, args.validation_start, smoke=args.smoke)
    settings = dict(
        protocol=PROTOCOL,
        mode=args.mode,
        identity=data.identity,
        run=data.run,
        split=data.split,
        seed=args.seed,
        batch_size=args.batch_size,
        accumulation=args.accumulation,
        workers=args.workers,
        lr=args.lr,
    )
    latest = folder / "latest.pt"
    state = load_file(latest) if args.resume else None
    if state:
        require(
            all(state[k] == v for k, v in settings.items()),
            "resume configuration/data mismatch",
        )
    norm = state["norm"] if state else data.fit()
    print(
        args.mode,
        dev,
        "train rows",
        norm["train"],
        "validation rows",
        norm["validation"],
        flush=True,
    )
    train = Pairs(data, norm, True, args.seed)
    validation = Pairs(data, norm, False, args.seed)
    seed_all(args.seed, dev)
    model = build_model(args.mode, dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    start, best = 0, float("inf")
    if state:
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        start, best = state["epoch"] + 1, state["best_val_loss"]
        del state
    require(start < args.epochs, "requested epochs already complete")
    for epoch in range(start, args.epochs):
        train.epoch = epoch
        # Epoch-specific seed also makes epoch-boundary resumes reproducible.
        seed_all(args.seed + epoch, dev)
        train_loss = pass_batches(model, train, args, dev, optimizer)
        scheduler.step()
        seed_all(args.seed + 1000000, dev)
        val_loss = pass_batches(model, validation, args, dev)
        print(
            "smoke" if args.smoke else f"epoch {epoch + 1}",
            train_loss,
            val_loss,
            flush=True,
        )
        improved = val_loss < best
        best = min(best, val_loss)
        record = dict(
            **settings,
            epoch=epoch,
            norm=norm,
            best_val_loss=best,
            train_loss=train_loss,
            val_loss=val_loss,
            model_state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict(),
        )
        atomic(latest, lambda f, state=record: torch.save(state, f))
        if args.smoke:
            prediction = smoke_sample(model, validation, dev, args.seed)
            restored, saved_norm = load_inference(latest, dev)
            require(norm == saved_norm, "checkpoint normalization mismatch")
            result = smoke_sample(restored, validation, dev, args.seed)
            torch.testing.assert_close(result, prediction, atol=1e-5, rtol=1e-5)
            print(
                "PASS reload max difference", (result - prediction).abs().max().item()
            )
            return
        if improved:
            atomic(folder / "best.pt", lambda f, state=record: torch.save(state, f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["conditional", "unconditional"], required=True
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="continuous/<run SHA> directory"
    )
    parser.add_argument(
        "--validation-start",
        required=True,
        help="first validation UTC, e.g. 2015-01-01",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="new checkpoint directory, or existing with --resume",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--smoke",
        action="store_true",
        help="first/last chunk, one update and temporary checkpoint",
    )
    options.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require(
        min(args.epochs, args.batch_size, args.accumulation) > 0
        and args.workers >= 0
        and 0 < args.lr < float("inf")
        and args.seed >= 0,
        "invalid training options",
    )
    if args.smoke:
        with tempfile.TemporaryDirectory() as tmp:
            run(args, Path(tmp))
        return
    require(args.output is not None, "set --output for a training run")
    folder = args.output.resolve()
    require(
        not folder.is_relative_to(args.data.resolve()),
        "keep outputs outside input data",
    )
    if args.resume:
        require((folder / "latest.pt").is_file(), "missing latest.pt")
    else:
        folder.mkdir(parents=True, exist_ok=False)
    with locked(folder / ".lock"):
        run(args, folder)


if __name__ == "__main__":
    main()
