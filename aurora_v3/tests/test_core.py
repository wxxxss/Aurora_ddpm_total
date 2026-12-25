"""Synthetic acceptance tests, no production inputs or persistent outputs."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import default_collate

from .. import train
from ..config import BASE, load, merge, validate
from ..data import LAT2, MLT2, geometry, inputs, mask, sector
from ..io import MLT, allowed, check_ticks, drivers, seconds, utc
from ..losses import terms
from ..models import Diffusion, deterministic, infer, invert, noisy, schedule
from ..scripts.generate_ovation import DEFAULT, config, drive, regrid

FILES = sorted((BASE.parent / "experiments").glob("*.yaml"))


def cfg(name):
    return load(next(p for p in FILES if p.stem.startswith(name)))


def band(center=70):
    return np.exp(-0.5 * ((LAT2 - center) / 1.4) ** 2).astype("f")


def batch(c):
    g = band(70 + 3 * np.sin(MLT2 * np.pi / 12))
    s = np.ones_like(g, bool)
    s[:6] = False
    q = s & sector(0, 8)
    k = s & ~q
    a = c["activity"]
    history = np.ones((a["points"], 2 * len(a["fields"])), np.float32)
    kw = dict(prior=band(67), activity=history)
    return g, s, q, k, kw


class Grid(unittest.TestCase):
    def test_rows(self):
        for x in [MLT, np.linspace(0, 24, 96)]:
            grid = np.broadcast_to(x, LAT2.shape).copy()
            f = np.cos((grid - 6) * np.pi / 12) + 1
            grid[1::2, grid[0] > 12] -= 24
            for i in range(80):
                grid[i] = np.roll(grid[i], i)
                f[i] = np.roll(f[i], i)
            z, a = regrid(LAT2, grid, f)
            assert np.all(z.argmax(1) == 24) and abs(a["integral_change"]) < 0.001
            assert np.max(abs(z[:, 0] - z[:, -1])) < 0.08
            for args in [
                (LAT2.T, grid.T, f.T),
                (LAT2[::-1], grid, f),
                (LAT2, grid + 0.12, f),
                (LAT2, grid, -f),
            ]:
                with self.assertRaises(ValueError):
                    regrid(*args)
        x = np.broadcast_to(np.linspace(0, 24, 96), LAT2.shape)
        f = np.zeros_like(x)
        f[:, -1] = 2
        z, a = regrid(LAT2, x, f)
        assert a["seam"] == 2 and (z[:, 0] == 1).all()

    def test_archive(self):
        from ..io import locked
        from ..scripts.generate_ovation import chunks, read

        class Mono:
            def get_flux_for_time(self, t, ec):
                return LAT2, MLT2, band(69)

        with (
            tempfile.TemporaryDirectory() as temp,
            patch(
                "aurora_v3.scripts.generate_ovation.drive",
                return_value=(5.0, dict(cdf={})),
            ) as drv,
        ):
            c = dict(config(DEFAULT), output=temp)
            rows = [dict(case="demo", time=utc("2012-02-29"))]

            def run():
                return list(chunks(c, rows, [Mono(), Mono()], True))

            np.testing.assert_allclose(run()[0][0], band(69) * 2)
            p = next(Path(temp).rglob("*.npz"))
            stamp = p.stat().st_mtime_ns
            run()
            self.assertEqual(stamp, p.stat().st_mtime_ns)
            with locked(p.parent / ".lock"):
                with self.assertRaises(OSError):
                    run()
            with self.assertRaises(ValueError):
                list(chunks(c, rows * 2, [], True))
            with p.open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaises(ValueError):
                read(p)
            c["output"] = str(Path(temp) / "fail")
            drv.return_value = (None, dict(cdf={}))
            assert not run()[0][1]["valid"]
            drv.return_value = (5.0, dict(cdf={}))
            assert run()[0][1]["valid"]

    def test_calendar(self):
        for a, b in [
            ("2012-02-29T23:55", "2012-03-01"),
            ("2011-12-31T23:55", "2012-01-01"),
        ]:
            assert seconds(b) - seconds(a) == 300
        t = seconds("2012-02-29")
        for pair in [[t, t], [t + 300, t], [t + 1, t + 301]]:
            with self.assertRaises(ValueError):
                check_ticks(np.array(pair), 2012, 2)
        assert not any(
            allowed(utc(x))
            for x in [
                "2005-02-01",
                "2006-01-02",
                "2008-01-01",
                "2009-01-01",
                "2016-01-01",
            ]
        )
        with patch(
            "aurora_v3.io.month", return_value=({t: 0}, {"By": np.array([2.0])}, "fake")
        ):
            x, _ = drivers("", [t, t + 300], ["By", "Bz"])
            assert x[0, 0] == 2 and np.isnan(x[1]).all() and np.isnan(x[:, 1]).all()
            assert drive(config(DEFAULT), dict(time=utc("2012-02-29")))[0] is None

    def test_policy(self):
        with self.assertRaises(ValueError):
            merge(cfg("m1"), {"training": {"typo": 1}})
        bad = cfg("m1")
        bad["model"]["fusion"] = "gated_fusion"
        with self.assertRaises(ValueError):
            validate(bad)
        for name in ["m3a", "m5"]:
            c = cfg(name)
            c["checkpoint"]["geometry" if name == "m3a" else "base"] = (
                "nonexistent/test.pt"
            )
            with self.assertRaises(ValueError):
                train.build(c, train.resolve(c))

    def test_masks(self):
        s = np.ones_like(LAT2, bool)
        s[:2] = False
        h = cfg("m1")["data"]["masking"]
        for w in h["widths"]:
            z = dict(h, widths=[w], weights=[1], center=0)
            a = mask(s, z, 43, sector(3, 1))[0]
            assert np.array_equal(a, mask(s, z, 43, sector(3, 1))[0])
            k = s & ~a
            q = s & a
            u = ~s
            assert ((k.astype(int) + q + u) == 1).all()
            if isinstance(w, int):
                assert a[:, 0].all() and a[:, -1].all() and a.sum() == 80 * w * 4
        assert not (sector(0, 6) & ~sector(0, 8)).any()
        assert not (sector(0, 8) & ~sector(0, 12)).any()
        assert not np.array_equal(mask(s, h, 101)[0], mask(s, h, 102)[0])


class Learning(unittest.TestCase):
    def test_activity_modes(self):
        for mode, fields in [
            ("mean", ["Bx", "By", "Bz", "Vsw", "Pdyn"]),
            ("history", ["Bz", "Vsw"]),
            ("history", ["AL", "AU"]),
            ("history", ["AL", "Pdyn", "SYM-H"]),
        ]:
            c = cfg("m4")
            c["activity"].update(mode=mode, fields=fields)
            validate(c)
            g, s, q, k, kw = batch(c)
            if mode == "mean":
                kw["activity"] = kw["activity"][:1]
            x = default_collate([inputs(c, g, k, **kw)])
            model = deterministic(c)
            y = infer(model, x)["mean"]
            x["activity"].zero_()
            assert not torch.equal(y, infer(model, x)["mean"])

    def test_gate(self):
        for mode in ["concatenation", "gated_fusion"]:
            c = cfg("m3b")
            c["model"]["fusion"] = mode
            g, s, q, k, kw = batch(c)
            x = default_collate([inputs(c, g, k, **kw)])
            model = deterministic(c)
            y = infer(model, x)["mean"]
            x["geo"].zero_()
            assert not torch.equal(y, infer(model, x)["mean"])

    def test_shapes(self):
        c = cfg("m2")
        q = torch.ones(1, 1, 80, 96, dtype=torch.bool)
        b = dict(k=~q, support=torch.zeros(1, 3, 80, 96))
        for center in [
            70,
            67 + MLT2 * 0.25,
            73 - MLT2 * 0.25,
            70 + np.abs(MLT2 - 12) * 0.3,
            "double",
            None,
        ]:
            g = (
                band(67) + band(73)
                if isinstance(center, str)
                else np.zeros_like(LAT2)
                if center is None
                else band(center)
            )
            feat = geometry(g, np.ones_like(g, bool), 0.2)
            if center is None:
                assert np.isnan(feat["center"]).all()
            elif isinstance(center, str):
                assert (feat["width"] > 3).all()
            else:
                assert np.max(abs(feat["center"] - center)) < 0.2
                assert np.allclose(feat["width"], 1.4, atol=0.1)
                assert np.allclose(
                    feat["trend"], np.roll(feat["center"], -4) - feat["center"]
                )
            y = torch.tensor(g, dtype=torch.float32)[None, None]

            def calc(x, q=q, y=y):
                p = dict(flux=x, logit=x, mu=x, exceed=torch.full((1, 3, 80, 96), 0.5))
                return terms(p, y, q, b, c)

            for k in ["width", "trend", "profile", "center", "regional", "edge"]:
                assert calc(y)[k][0] < 1e-6
            if center is None:
                assert calc(y)["profile"][1] == 0
            else:
                shifted = calc(torch.roll(y, 4, 2))
                assert (
                    shifted["center"][0] > 1
                    and shifted["profile"][0] > 1
                    and shifted["trend"][1] == 96
                )
                assert calc(y * 2)["regional"][0] > 0 and calc(y * 0)["center"][0] > 1
                assert calc(torch.roll(y, 2, 2), q & (y > 1))["center"][1] == 0

    def test_diffusion(self):
        z = schedule(200)
        assert z[0] == 1 and z[-1] == 0 and (z[1:] < z[:-1]).all()
        y = torch.rand(3, 1, 80, 96)
        n = torch.randn_like(y)
        a = z[[0, 100, 200]][:, None, None, None]
        r, v = noisy(y, torch.zeros_like(y), y >= 0, n, a, 2.0)
        f, e = invert(r, v, a)
        torch.testing.assert_close(f, torch.log1p(y) / 2)
        torch.testing.assert_close(e, n)
        q = y > 0.6
        u = noisy(y * 0 + 2, y * 0, q, n, a, 1.0)[0]
        assert torch.equal(u[~q], (n * (1 - a).sqrt())[~q])
        assert (
            terms(dict(v=(~q).float(), target=y * 0), y, q, {}, cfg("m5"))["diffusion"][
                0
            ]
            == 0
        )

    def test_no_leak(self):
        for name in ["m0", "m1", "m2", "m3a", "m3b", "m4", "m5", "p0"]:
            c = cfg(name)
            base = train.resolve(c)
            g, s, q, k, kw = batch(base)
            h = g.copy()
            h[q] = 300
            h[~s] = np.nan
            a, b = [default_collate([inputs(base, x, k, **kw)]) for x in (g, h)]
            assert all(torch.equal(v, b[key]) for key, v in a.items())
            model = Diffusion(c, base) if name == "m5" else deterministic(c)
            if name == "m5":
                model.scale.fill_(0.25)
            z = infer(model, a, 2, 9, 3)
            other = infer(model, b, 2, 9, 3)
            assert torch.equal(z["members"], other["members"]) and torch.equal(
                z["mean"][a["k"]], a["known"][a["k"]]
            )
            if name == "m5":
                assert not torch.equal(z["mean"], infer(model, b, 1, 10, 3)["mean"])
            if name == "m2":
                p = model(a)["exceed"]
                assert (p[:, 1:] <= p[:, :-1]).all()
            if name in ("m3b", "m4", "m3a"):
                key = "activity" if name == "m4" else "geo"
                b[key] = torch.zeros_like(a[key])
                assert not torch.equal(z["mean"], infer(model, b)["mean"])

    def test_sparse(self):
        c = cfg("m2")
        g = np.zeros_like(LAT2, dtype="f")
        model = deterministic(c)
        for count in [0, 1, 7]:
            k = np.zeros_like(g, bool)
            k.flat[:count] = True
            g.flat[0] = 500 if count else 0
            a = default_collate([inputs(c, g, k)])
            assert torch.isfinite(infer(model, a)["mean"]).all()
        for att in ["self", "none"]:
            c["model"]["attention"] = att
            assert torch.isfinite(infer(deterministic(c), a)["mean"]).all()

    def test_base_swap(self):
        c = cfg("m5")
        base = cfg("m1")
        with tempfile.TemporaryDirectory() as td:
            net, _ = train.build(c, base, train.temporary_weights(c, base, Path(td)))
            assert not any(p.requires_grad for p in net.base.parameters())

    def test_smoke(self):
        class Fixture(torch.utils.data.Dataset):
            epoch = 0

            def __len__(self):
                return 2

            def __getitem__(self, i):
                return (
                    inputs(base, g, k, **kw),
                    torch.tensor(g[None]),
                    torch.tensor(q[None]),
                    "8",
                    0,
                    np.zeros(3),
                )

        for path in FILES:
            c = load(path)
            base = train.resolve(c)
            g, s, q, k, kw = batch(base)
            with (
                tempfile.TemporaryDirectory() as td,
                patch.object(
                    train,
                    "prepare",
                    return_value=(Fixture(), Fixture(), "synthetic", {}),
                ),
            ):
                train.run(c, torch.device("cpu"), Path(td), smoke=True)


if __name__ == "__main__":
    unittest.main()
