"""MLT-periodic U-Nets and conditional v residual diffusion."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .io import require


class WrapConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.conv = nn.Conv2d(a, b, 3, padding=(1, 0), bias=False)

    def forward(self, x):
        return self.conv(torch.cat((x[..., -1:], x, x[..., :1]), -1))


def block(a, b):
    return nn.Sequential(
        WrapConv(a, b),
        nn.GroupNorm(8, b),
        nn.SiLU(),
        WrapConv(b, b),
        nn.GroupNorm(8, b),
        nn.SiLU(),
    )


class Residual(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.path = block(a, b)
        self.skip = nn.Identity() if a == b else nn.Conv2d(a, b, 1)

    def forward(self, x):
        return self.path(x) + self.skip(x)


def decoder(ch, unit):
    return nn.ModuleList(unit(a + b, b) for a, b in zip(ch[:0:-1], ch[-2::-1]))


def decode(x, skips, layers):
    for s, layer in zip(reversed(skips), layers):
        x = layer(
            torch.cat([F.interpolate(x, size=s.shape[-2:], mode="nearest"), s], 1)
        )
    return x


class V2(nn.Module):
    """Same parameter names and ordering as stage6a_direct.UNet."""

    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList([block(5, 32), block(32, 64), block(64, 128)])
        self.mid = block(128, 256)
        self.dec = decoder([32, 64, 128, 256], block)
        self.head = nn.Conv2d(32, 1, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.constant_(self.head.bias, -3.0)

    def forward(self, b):
        x = b["x"]
        s = []
        for layer in self.enc:
            x = layer(x)
            s.append(x)
            x = F.avg_pool2d(x, 2)
        z = F.softplus(self.head(decode(self.mid(x), s, self.dec)).float())
        return dict(flux=torch.where(b["k"], b["known"], torch.expm1(z)), log=z)


class Encoder(nn.Module):
    def __init__(self, n, ch, unit):
        super().__init__()
        self.layers = nn.ModuleList(unit(a, b) for a, b in zip([n] + ch, ch))

    def forward(self, x):
        out = []
        for i, layer in enumerate(self.layers):
            x = layer(F.avg_pool2d(x, 2) if i else x)
            out.append(x)
        return out


class Spatial(nn.Module):
    def __init__(self, n, depth, cross):
        super().__init__()
        self.cross = cross
        self.factor = 2 ** (depth - 1)
        h, w = 80 // self.factor, 96 // self.factor
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, h), torch.arange(w) * 2 * math.pi / w, indexing="ij"
        )
        dy = y.flatten()[:, None] - y.flatten()
        dx = x.flatten()[:, None] - x.flatten()
        self.register_buffer("rel", torch.stack([dy, dx.sin(), dx.cos()], -1))
        self.bias = nn.Linear(3, 1, bias=False)
        self.q = nn.Linear(n, n)
        self.kv = nn.Linear(n, n * 2, bias=False)
        self.proj = nn.Linear(n, n, bias=False)

    def forward(self, x, k, query):
        z = x.flatten(2).transpose(1, 2)
        key, val = self.kv(z).chunk(2, dim=-1)
        score = (
            torch.bmm(self.q(z), key.transpose(1, 2)).float() / math.sqrt(z.shape[-1])
            + self.bias(self.rel).squeeze(-1).float()
        )
        if self.cross:
            ok = F.max_pool2d(k.float(), self.factor).flatten(2) > 0
            score = score.masked_fill(~ok, -1e9)
        w = score.softmax(-1)
        if self.cross:
            w = w * ok
        out = self.proj(torch.bmm(w.to(val.dtype), val)).transpose(1, 2).reshape_as(x)
        if self.cross:
            out = out * F.max_pool2d(query.float(), self.factor)
        return x + out


class Fusion(nn.Module):
    def __init__(self, n, mode):
        super().__init__()
        self.cat = mode == "concatenation"
        self.join = nn.Conv2d(2 * n + 3, n, 1)
        if not self.cat:
            self.project = nn.Conv2d(n, n, 1)

    def forward(self, x, g, info):
        h = self.join(torch.cat([x, g, info], 1))
        return h if self.cat else x + h.sigmoid() * self.project(g)


class Conditions(nn.Module):
    def __init__(self, m, a, ch):
        super().__init__()
        self.dropout = a["dropout"]
        self.sources = []
        if m["context"]:
            self.sources.append("context")
            self.context = nn.Sequential(
                nn.Linear(65, 64), nn.SiLU(), nn.Linear(64, 64)
            )
        if a["mode"] != "none":
            self.sources.append("activity")
            n = len(a["fields"]) * 2
            self.activity = (
                nn.Sequential(
                    nn.Conv1d(n, 64, 3, padding=1),
                    nn.SiLU(),
                    nn.Conv1d(64, 64, 3, padding=1),
                    nn.SiLU(),
                    nn.AdaptiveAvgPool1d(1),
                    nn.Flatten(),
                )
                if a["mode"] == "history"
                else nn.Sequential(nn.Flatten(), nn.Linear(n, 64), nn.SiLU())
            )
        self.film = nn.ModuleList(nn.Linear(64 * len(self.sources), 2 * n) for n in ch)

    def forward(self, b, features):
        z = []
        if "context" in self.sources:
            z.append(self.context(b["context"]))
        if "activity" in self.sources:
            a = b["activity"]
            if self.training:
                a = a * (torch.rand((len(a), 1, 1), device=a.device) >= self.dropout)
            z.append(self.activity(a.transpose(1, 2)))
        cond = torch.cat(z, 1)
        out = []
        for x, layer in zip(features, self.film):
            gain, shift = layer(cond).chunk(2, 1)
            out.append(x * (1 + gain[:, :, None, None]) + shift[:, :, None, None])
        return out


class Reconstruction(nn.Module):
    def __init__(self, c):
        super().__init__()
        m = c["model"]
        ch = m["channels"]
        unit = Residual if m["block"] == "residual" else block
        self.obs = Encoder(len(c["data"]["features"]), ch, unit)
        if m["geometry"] != "none":
            self.geometry = Encoder(len(m["geometry_features"]), ch, unit)
            self.fuse = nn.ModuleList(Fusion(n, m["fusion"]) for n in ch)
        if m["context"] or c["activity"]["mode"] != "none":
            self.cond = Conditions(m, c["activity"], ch)
        if m["attention"] != "none":
            self.attn = Spatial(ch[-1], len(ch), m["attention"] == "cross")
        self.dec = decoder(ch, unit)
        n = 1 if m["heads"] == "single" else (5 if m["exceedance"] else 2)
        self.head = nn.Conv2d(ch[0], n, 1)

    def forward(self, b):
        xs = self.obs(b["x"])
        if hasattr(self, "geometry"):
            gs = self.geometry(b["geo"])
            xs = [
                layer(x, g, F.avg_pool2d(b["support"], 2**i))
                for i, (layer, x, g) in enumerate(zip(self.fuse, xs, gs))
            ]
        if hasattr(self, "cond"):
            xs = self.cond(b, xs)
        if hasattr(self, "attn"):
            xs[-1] = self.attn(xs[-1], b["k"], b["query"])
        h = self.head(decode(xs[-1], xs[:-1], self.dec)).float()
        out = {}
        if h.size(1) == 1:
            f = F.softplus(h)
        else:
            p = h[:, :1].sigmoid()
            mu = F.softplus(h[:, 1:2])
            f = p * mu
            out.update(logit=h[:, :1], mu=mu)
            if h.size(1) == 5:
                probs = []
                for conditional in h[:, 2:].sigmoid().chunk(3, 1):
                    p = p * conditional
                    probs.append(p)
                out["exceed"] = torch.cat(probs, 1)
        out["flux"] = torch.where(b["k"], b["known"], f)
        return out


def deterministic(c):
    return V2() if c["model"]["block"] == "v2" else Reconstruction(c)


def schedule(n):
    a = np.cos((np.arange(n + 1) / n + 0.008) / 1.008 * np.pi / 2) ** 2
    a /= a[0]
    a[-1] = 0.0
    return torch.tensor(a, dtype=torch.float32)


def noisy(y, mu, q, noise, alpha, scale):
    A = alpha.sqrt()
    B = (1 - alpha).sqrt()
    r = torch.where(q, (torch.log1p(torch.where(q, y, 0.0)) - mu) / scale, 0.0)
    return A * r + B * noise, A * noise - B * r


def invert(r, v, a):
    return a.sqrt() * r - (1 - a).sqrt() * v, (1 - a).sqrt() * r + a.sqrt() * v


class Diffusion(nn.Module):
    def __init__(self, c, base_cfg):
        super().__init__()
        self.base = deterministic(base_cfg)
        self.cfg = c["diffusion"]
        ch = c["model"]["channels"]
        self.register_buffer("a", schedule(self.cfg["steps"]))
        self.register_buffer("scale", torch.tensor(self.cfg["scale"]))
        self.register_buffer(
            "freq", torch.exp(-math.log(10000) * torch.arange(32) / 31)
        )
        self.enc = Encoder(len(base_cfg["data"]["features"]) + 3, ch, Residual)
        self.time = nn.Sequential(
            nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 2 * sum(ch))
        )
        self.dec = decoder(ch, Residual)
        self.head = nn.Conv2d(ch[0], 1, 1)
        self.sizes = [2 * v for v in ch]

    def predict(self, b, mu, r, t):
        z = torch.cat([b["x"], mu, b["query"].float(), r], 1)
        angle = t.float()[:, None] * self.freq
        film = self.time(torch.cat([angle.sin(), angle.cos()], 1)).split(self.sizes, 1)
        layers = []
        for x, sc in zip(self.enc(z), film):
            a, h = sc.chunk(2, dim=1)
            layers.append(x * (1 + a[:, :, None, None]) + h[:, :, None, None])
        return self.head(decode(layers[-1], layers[:-1], self.dec)).float() * b["query"]

    def forward(self, b, y, q):
        mu = torch.log1p(self.base(b)["flux"])
        t = torch.randint(1, len(self.a), (len(mu),), device=mu.device)
        # U has noise only, never a residual label. No support indicator is exposed.
        r, target = noisy(
            y,
            mu,
            q,
            torch.randn_like(mu) * b["query"],
            self.a[t][:, None, None, None],
            self.scale,
        )
        return dict(v=self.predict(b, mu, r, t), target=target)

    @torch.no_grad()
    def sample(self, b, noise, steps=None):
        mu = torch.log1p(self.base(b)["flux"])
        r = noise * b["query"]
        n = self.cfg["steps"]
        steps = steps or self.cfg["sampling_steps"]
        require(
            1 <= steps <= n and self.scale.item() > 0,
            "uncalibrated diffusion or invalid steps",
        )
        grid = np.linspace(n, 0, steps + 1).round().astype(int).tolist()
        for i, j in zip(grid, grid[1:]):
            t = torch.full((len(r),), i, device=r.device, dtype=torch.long)
            r0, eps = invert(r, self.predict(b, mu, r, t), self.a[i])
            r = (self.a[j].sqrt() * r0 + (1 - self.a[j]).sqrt() * eps) * b["query"]
        return torch.where(
            b["k"], b["known"], torch.expm1((mu + self.scale * r).clamp_min(0))
        )


@torch.no_grad()
def infer(model, b, draws=None, seed=0, steps=None):
    model.eval()
    if isinstance(model, Diffusion):
        gen = torch.Generator().manual_seed(seed)
        fields = torch.stack(
            [
                model.sample(
                    b,
                    torch.randn(b["known"].shape, generator=gen).to(b["x"].device),
                    steps,
                )
                for _ in range(draws or model.cfg["inference_draws"])
            ]
        )
    else:
        fields = model(b)["flux"][None]
    require(torch.isfinite(fields).all().item(), "nonfinite prediction")

    # CPU quantiles also work with torch_npu versions without quantile support.
    def visible(x):
        return torch.where(b["k"] | b["query"], x, float("nan"))

    mean = torch.where(b["k"], b["known"], fields.mean(0))
    quant = torch.quantile(fields.cpu(), torch.tensor([0.05, 0.5, 0.95]), dim=0).to(
        fields.device
    )
    return dict(
        members=visible(fields),
        mean=visible(mean),
        std=visible(fields.std(0, unbiased=False)),
        quantiles=visible(quant),
    )
