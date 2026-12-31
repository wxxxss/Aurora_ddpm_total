# DDPM 训练协议回归
# 方法　用合成样本检查时间配对、噪声调度、已知像素约束、MLT 周期性和条件分支。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　test_ovation_ddpm.py

"""CPU regression tests for matched OVATION training and spaced DDPM sampling."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'test_ovation_ddpm.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]


import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from aurora_v3.io import LAT, MLT, SOLAR, UNITS, sha
from aurora_v3.scripts.generate_ovation import UNIT
from data.ovation_pairs import OvationRun, Pairs
from models.ovation_ddpm import OvationDDPM
from models.ovation_unet import OvationUNet


class Pairing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.split = "2000-01-01T00:20:00"
        for offset in [0, 3]:
            self.write(offset)

    def write(self, offset, delta=0):
        rows = []
        flux = np.zeros((3, 80, 96), dtype="f")
        for i in range(3):
            j = offset + i
            tick = 946684800 + j * 300
            rows.append(
                dict(
                    utc=f"2000-01-01T00:{j * 5:02d}:00",
                    case=str(tick),
                    valid=j != 1,
                    driver=dict(ticks=[tick + delta], solar=[[j, 1, 2, 400, 1]]),
                )
            )
            flux[i] = float(j) if j != 1 else np.nan
        policy = dict(
            mode="continuous",
            driver="instantaneous",
            minutes=5,
            chunk=3,
            start="2000-01-01",
            stop="2000-01-01T00:30:00",
            smoke=False,
        )
        meta = dict(
            run=self.base.name,
            unit=UNIT,
            fields=SOLAR,
            units=[UNITS[f] for f in SOLAR],
            rows=rows,
            policy=policy,
        )
        path = self.base / f"{offset:08d}.npz"
        np.savez(path, mlat=LAT, mlt=MLT, flux=flux, meta=json.dumps(meta))
        path.with_suffix(".sha256").write_text(sha(path))

    def test_pairing_after_gap_and_split_inside_chunk(self):
        run = OvationRun(self.base, self.split)
        stats = run.fit()
        self.assertEqual((stats["train"], stats["validation"]), (3, 2))
        self.assertAlmostEqual(stats["aurora"]["range"], np.log(4), places=6)
        for training, wanted in ((True, [0, 2, 3]), (False, [4, 5])):
            seen = []
            for image, wind, tick in Pairs(run, stats, training, 27):
                j = (tick - 946684800) // 300
                seen.append(j)
                self.assertAlmostEqual(wind[0].item(), j / 3, places=6)
                self.assertAlmostEqual(
                    image[0, 0, 0].item(), np.log1p(j) / np.log(4), places=6
                )
            self.assertEqual(sorted(seen), wanted)

    def test_reject_shifted_driver_and_changed_chunk(self):
        run = OvationRun(self.base, self.split)
        self.write(3, 300)
        with self.assertRaisesRegex(ValueError, "changed"):
            run.fit()
        with self.assertRaisesRegex(ValueError, "misaligned"):
            OvationRun(self.base, self.split).fit()


class Probe(nn.Module):
    def __init__(self, conditional):
        super().__init__()
        self.conditional = conditional
        self.calls = []

    def forward(self, x, t, solar=None):
        self.calls.append((int(t[0]), x.clone()))
        return torch.zeros_like(x)


class Protocol(unittest.TestCase):
    def test_path_and_posterior(self):
        m = OvationDDPM(Probe(False))
        for steps in (250, 300, 1000):
            path = m.sampling_path(steps, r=1)
            self.assertEqual((path[0], path[-2], path[-1]), (999, 0, -1))
            self.assertEqual(len(set(path)), steps + 1)
            self.assertTrue(all(a > b for a, b in zip(path, path[1:])))
        x = torch.randn(2, 1, 4, 6)
        e = torch.randn_like(x)
        z = torch.randn_like(x)
        for t, previous in [(700, 699), (700, 128), (999, 600), (0, -1)]:
            a = m.alphas_cumprod[t].double()
            b = m.alphas_cumprod[previous].double() if previous >= 0 else 1.0
            alpha = a / b
            mean = (
                x.double() - (1 - alpha) * e.double() / (1 - a).sqrt()
            ) / alpha.sqrt()
            variance = (1 - b) * (1 - alpha) / (1 - a)
            expected = mean + variance.sqrt() * z
            actual = m.reverse(x, e, t, previous, z, clip_denoised=False)
            torch.testing.assert_close(actual, expected.float(), rtol=2e-4, atol=1e-4)

    def test_shared_noise_path_and_observed_preservation(self):
        mask = torch.zeros(1, 1, 80, 96, dtype=torch.bool)
        mask[..., 2:16] = True
        image = torch.full(mask.shape, float("nan"))
        image[mask] = 1.25
        records = []
        for conditional in [False, True]:
            net = Probe(conditional)
            model = OvationDDPM(net).eval()
            wind = torch.ones(1, 5) if conditional else None
            torch.manual_seed(35)
            pred = model.sample(image, mask, wind, num_inference_steps=7, j=2, r=2)
            self.assertTrue(torch.isfinite(pred).all())
            self.assertTrue(torch.equal(pred[mask], image[mask]))
            self.assertEqual(net.calls[0][0], 999)
            self.assertEqual(net.calls[-1][0], 0)
            self.assertAlmostEqual(net.calls[0][1][~mask].std().item(), 1, delta=0.05)
            self.assertGreater(len(net.calls), 7)
            records.append(net.calls)
            torch.manual_seed(35)
            second = model.sample(
                image.nan_to_num(nan=500), mask, wind, num_inference_steps=7, j=2, r=2
            )
            self.assertTrue(torch.equal(pred, second))
        self.assertEqual(len(records[0]), len(records[1]))
        for left, right in zip(*records):
            self.assertEqual(left[0], right[0])
            self.assertTrue(torch.equal(left[1], right[1]))

    def test_cyclic_mlt_and_no_latitude_wrap(self):
        net = OvationUNet(False, width=8)
        grid = net.coords[0]
        self.assertEqual(tuple(grid.shape), (3, 80, 96))
        self.assertAlmostEqual(grid[1, 0, 24].item(), 1.0)
        self.assertAlmostEqual(grid[2, 0, 48].item(), -1.0)
        d = (grid[..., 0] - grid[..., -1]).norm()
        torch.testing.assert_close(d, (grid[..., 1] - grid[..., 0]).norm())
        layer = net.down[0].conv1
        layer.conv.weight.data.fill_(1.0)
        impulse = torch.zeros(1, 4, 80, 96)
        impulse[0, 0, 0, -1] = 1
        out = layer(impulse)
        self.assertEqual(out[0, 0, 0, 0].item(), 1.0)
        self.assertEqual(out[0, 0, -1, -1].item(), 0.0)

    def test_film_and_both_backbones(self):
        torch.manual_seed(61)
        x = torch.randn(2, 1, 80, 96)
        t = torch.tensor([5, 401])
        for enabled in (True, False):
            net = OvationUNet(enabled, width=8).eval()
            wind = torch.rand(2, 5, requires_grad=True) if enabled else None
            y = net(x, t, wind)
            self.assertEqual(y.shape, x.shape)
            y.square().mean().backward()
            self.assertTrue(
                all(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in net.parameters()
                )
            )
            blocks = [*net.down, net.middle, *net.up]
            if enabled:
                self.assertTrue(all(b.wind.weight.grad.abs().max() > 0 for b in blocks))
                self.assertTrue((wind.grad.abs().sum(0) > 0).all())
                self.assertGreater((net(x, t, wind + 0.3) - y).std().item(), 1e-6)
            else:
                self.assertTrue(all(b.wind is None for b in blocks))
                with self.assertRaises(ValueError):
                    net(x, t, torch.rand(2, 5))


if __name__ == "__main__":
    unittest.main()
