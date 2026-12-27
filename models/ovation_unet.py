"""A common magnetic-coordinate U-Net for conditional and unconditional DDPM."""

import torch
from torch import nn
from torch.nn import functional as F

from aurora_v3.io import LAT, MLT, require
from aurora_v3.models import WrapConv
from models.simplenet import AttentionBlock, SinusoidalPositionEmbeddings
from models.unet import SolarWindEncoder


def coordinates():
    latitude = torch.as_tensor((LAT - 70) / 20, dtype=torch.float32)[:, None]
    angle = torch.as_tensor(MLT * (2 * torch.pi / 24), dtype=torch.float32)[None, :]
    return torch.stack(torch.broadcast_tensors(latitude, angle.sin(), angle.cos()))


class ConvBlock(nn.Module):
    def __init__(self, inputs, channels, conditional):
        super().__init__()
        self.conv1 = WrapConv(inputs, channels)
        self.conv2 = WrapConv(channels, channels)
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.time = nn.Linear(256, channels)
        self.wind = nn.Linear(256, 2 * channels) if conditional else None

    def forward(self, x, time, wind):
        h = self.norm1(self.conv1(x)) + self.time(time)[:, :, None, None]
        h = self.norm2(self.conv2(F.silu(h)))
        if self.wind is not None:
            scale, shift = self.wind(wind).chunk(2, dim=1)
            h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return F.silu(h)


class OvationUNet(nn.Module):
    """Single flux channel, fixed MLAT and cyclic MLT. Predict epsilon."""

    def __init__(self, conditional, width=64):
        super().__init__()
        require(width > 0 and width % 8 == 0, "width must be a multiple of eight")
        self.conditional = conditional
        self.register_buffer("coords", coordinates()[None], persistent=False)
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(256),
            nn.Linear(256, 1024),
            nn.GELU(),
            nn.Linear(1024, 256),
        )
        channels = [width * 2**i for i in range(5)]
        self.down = nn.ModuleList(
            ConvBlock(a, b, conditional)
            for a, b in zip([4] + channels[:3], channels[:4])
        )
        self.middle = ConvBlock(channels[-2], channels[-1], conditional)
        self.attention = AttentionBlock(channels[-1])
        self.upsample = nn.ModuleList()
        self.up = nn.ModuleList()
        for ch in reversed(channels[:-1]):
            self.upsample.append(nn.ConvTranspose2d(2 * ch, ch, 2, stride=2))
            self.up.append(ConvBlock(2 * ch, ch, conditional))
        self.head = nn.Conv2d(width, 1, 1)
        self.wind_encoder = SolarWindEncoder(input_dim=5) if conditional else None

    def forward(self, x, timestep, solar_wind=None):
        require(
            x.shape[1:] == (1, 80, 96) and timestep.shape == (len(x),),
            "flux or time shape",
        )
        if self.conditional:
            require(
                solar_wind is not None and solar_wind.shape == (len(x), 5),
                "expected [B,5] solar wind",
            )
            wind = self.wind_encoder(solar_wind)
        else:
            require(solar_wind is None, "unconditional model takes no solar wind")
            wind = None
        time = self.time_mlp(timestep)
        h = torch.cat([x, self.coords.expand(len(x), -1, -1, -1)], dim=1)
        skips = []
        for block in self.down:
            h = block(h, time, wind)
            skips.append(h)
            h = F.max_pool2d(h, 2)
        h = self.attention(self.middle(h, time, wind))
        for upsample, block, skip in zip(self.upsample, self.up, reversed(skips)):
            h = block(torch.cat([upsample(h), skip], dim=1), time, wind)
        return self.head(h)
