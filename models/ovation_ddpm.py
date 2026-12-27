"""Common VP/DDPM forward and observation-constrained sampler for the two priors."""

import torch

from aurora_v3.io import require
from models.ddpm import DDPM


class OvationDDPM(DDPM):
    """Reuse the original cosine schedule, forward process and RePaint jump order."""

    def __init__(self, generator, num_train_steps=1000):
        require(num_train_steps >= 2, "need at least two training steps")
        super().__init__(generator, num_train_steps=num_train_steps, schedule="cosine")
        # Move schedule tensors with the network and reconstruct them on load.
        for name in ("betas", "alphas", "alphas_cumprod", "one"):
            value = getattr(self, name)
            delattr(self, name)
            self.register_buffer(name, value, persistent=False)

    def forward(self, x, timesteps, solar_wind=None):
        if self.generator.conditional:
            require(solar_wind is not None, "conditional model needs solar wind")
            return self.generator(x, timesteps, solar_wind)
        require(solar_wind is None, "unconditional model takes no solar wind")
        return self.generator(x, timesteps)

    def set_inference_timesteps(self, num_inference_steps=250):
        require(
            2 <= num_inference_steps <= self.num_train_timesteps,
            "invalid inference steps",
        )
        self.num_inference_steps = num_inference_steps
        self.timesteps = (
            torch.linspace(
                self.num_train_timesteps - 1,
                0,
                num_inference_steps,
                dtype=torch.float64,
            )
            .round()
            .long()
        )

    def sampling_path(self, steps, n_sample=1, j=10, r=10):
        require(min(n_sample, j, r) >= 1, "invalid resampling options")
        self.set_inference_timesteps(steps)
        grid = self.timesteps.flip(0).tolist()
        order = self.get_inference_schedule(
            t_T=steps, n_sample=n_sample, jump_len=j, jump_n_sample=r
        )
        return [grid[i] if i >= 0 else -1 for i in order]

    def reverse(self, x, epsilon, t, previous, noise, *, clip_denoised=True):
        """DDPM posterior on the actual interval t -> previous. -1 is clean."""
        a = self.alphas_cumprod[t]
        clean = (x - (1 - a).sqrt() * epsilon) / a.sqrt()
        # Epsilon error is amplified by about 20,000 at the last cosine step.
        # Constrain the x0 estimate only. Never clip the observed pixels or xt.
        if clip_denoised:
            clean = clean.clamp(0, 1)
        if previous == -1:
            return clean
        b = self.alphas_cumprod[previous]
        ratio = a / b
        beta = 1 - ratio
        mean = (b.sqrt() * beta * clean + ratio.sqrt() * (1 - b) * x) / (1 - a)
        variance = beta * (1 - b) / (1 - a)
        return mean + variance.clamp_min(0).sqrt() * noise

    @torch.no_grad()
    def sample(
        self,
        image,
        mask,
        solar_point=None,
        num_inference_steps=250,
        n_sample=1,
        j=10,
        r=10,
        *,
        clip_denoised=True,
    ):
        """Inputs use training normalization. True mask entries are observations."""
        require(not self.training, "call eval() before sampling")
        require(
            image.shape == mask.shape and image.ndim == 4 and image.shape[1] == 1,
            "expected matching [B,1,H,W] image and mask",
        )
        require(torch.isfinite(mask).all().item(), "nonfinite mask")
        known = mask.to(image.device) > 0.5
        observed = torch.where(known, image, torch.zeros_like(image))
        require(torch.isfinite(observed).all().item(), "nonfinite observation")
        if solar_point is not None:
            require(torch.isfinite(solar_point).all().item(), "nonfinite solar wind")
        path = self.sampling_path(num_inference_steps, n_sample, j, r)
        x = torch.randn_like(image)
        for t, target in zip(path, path[1:]):
            if target > t:
                ratio = self.alphas_cumprod[target] / self.alphas_cumprod[t]
                x = ratio.sqrt() * x + (1 - ratio).sqrt() * torch.randn_like(x)
                continue
            times = torch.full((len(image),), t, device=image.device, dtype=torch.long)
            current = torch.where(known, self.add_noise(observed, times)[0], x)
            epsilon = self(current, times, solar_point)
            noise = torch.randn_like(x) if target >= 0 else None
            x = self.reverse(
                current, epsilon, t, target, noise, clip_denoised=clip_denoised
            )
        result = torch.where(known, observed, x)
        require(torch.isfinite(result).all().item(), "nonfinite sample")
        return result
