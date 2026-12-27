"""Stream matched five-minute OVATION flux and OMNI from one generator run."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from aurora_v3.io import SOLAR, UNITS, digest, require, seconds, utc
from aurora_v3.scripts.generate_ovation import read


class OvationRun:
    """One continuous run with a UTC split shared by both diffusion models."""

    def __init__(self, folder, validation_start, *, smoke=False):
        self.folder = Path(folder)
        _, meta = read(self.folder / "00000000.npz")
        self.policy = policy = meta["policy"]
        self.run = meta["run"]
        require(self.folder.name == self.run, "select a single run directory")
        require(
            policy["mode"] == "continuous"
            and policy["driver"] == "instantaneous"
            and policy["minutes"] == 5
            and not policy["smoke"],
            "expected a continuous five-minute instantaneous production run",
        )
        self.start = seconds(policy["start"])
        self.stop = seconds(policy["stop"])
        self.split = seconds(validation_start)
        require(
            self.start < self.split < self.stop
            and self.split % 300 == 0
            and utc(validation_start).microsecond == 0,
            "invalid UTC split",
        )
        self.size = (self.stop - self.start) // 300
        self.chunk = int(policy["chunk"])
        offsets = list(range(0, self.size, self.chunk))
        if smoke:
            offsets = sorted({offsets[0], offsets[-1]})
        self.offsets = offsets
        self.checksums = {}
        for offset in offsets:
            path = self.path(offset)
            require(path.is_file(), f"missing chunk {path.name}")
            self.checksums[offset] = path.with_suffix(".sha256").read_text().strip()
        self.identity = digest([self.run, self.split, self.checksums])

    def path(self, offset):
        return self.folder / f"{offset:08d}.npz"

    def load(self, offset):
        path = self.path(offset)
        require(
            path.with_suffix(".sha256").read_text().strip() == self.checksums[offset],
            f"chunk changed during training: {path.name}",
        )
        flux, meta = read(path)
        require(
            meta["run"] == self.run
            and meta["policy"] == self.policy
            and meta["fields"] == SOLAR
            and meta["units"] == [UNITS[k] for k in SOLAR],
            f"wrong run or solar schema in {path.name}",
        )
        require(
            len(flux) == min(self.chunk, self.size - offset), f"short chunk {path.name}"
        )
        keep, wind, ticks = [], [], []
        for i, row in enumerate(meta["rows"]):
            expected = self.start + (offset + i) * 300
            stamp = utc(row["utc"])
            require(
                stamp.microsecond == 0
                and seconds(stamp) == expected
                and row["case"] == str(expected)
                and type(row["valid"]) is bool,
                f"{path.name} row {i}: wrong UTC or case",
            )
            if not row["valid"]:
                continue
            driver = row["driver"]
            solar = np.asarray(driver["solar"], dtype=np.float32)
            require(
                driver["ticks"] == [expected]
                and solar.shape == (1, 5)
                and np.isfinite(solar).all()
                and solar[0, 3] > 0
                and solar[0, 4] >= 0,
                f"{path.name} row {i}: invalid or misaligned OMNI",
            )
            keep.append(i)
            wind.append(solar[0])
            ticks.append(expected)
        return (
            flux[keep],
            np.asarray(wind, dtype=np.float32).reshape(-1, 5),
            np.asarray(ticks, dtype=np.int64),
        )

    def fit(self):
        """Stream the training partition once. No validation values enter the bounds."""
        low, high = np.full(6, np.inf), np.full(6, -np.inf)
        n_train, n_val = 0, 0
        for offset in self.offsets:
            flux, wind, ticks = self.load(offset)
            selected = ticks < self.split
            n_train += int(selected.sum())
            n_val += int((~selected).sum())
            if selected.any():
                f, w = np.log1p(flux[selected]), wind[selected]
                low = np.minimum(low, np.r_[f.min(), w.min(0)])
                high = np.maximum(high, np.r_[f.max(), w.max(0)])
        require(n_train and n_val, "both partitions need valid rows")
        span = high - low
        span[span == 0] = 1.0
        return {
            "aurora": {"min": float(low[0]), "range": float(span[0])},
            "omni": {"min": low[1:].tolist(), "range": span[1:].tolist()},
            "fields": SOLAR,
            "train": n_train,
            "validation": n_val,
        }


class Pairs(IterableDataset):
    """Randomize blocks and rows together so each worker reads a block only once."""

    def __init__(self, run, norm, training, seed):
        self.run, self.norm, self.training, self.seed = run, norm, training, seed
        self.epoch = 0

    def __iter__(self):
        run = self.run
        offsets = [
            j
            for j in run.offsets
            if (
                run.start + j * 300 < run.split
                if self.training
                else run.start + (j + run.chunk) * 300 > run.split
            )
        ]
        rng = np.random.default_rng([self.seed, self.epoch])
        if self.training:
            rng.shuffle(offsets)
        worker = get_worker_info()
        if worker:
            offsets = offsets[worker.id :: worker.num_workers]
        a, w = self.norm["aurora"], self.norm["omni"]
        for offset in offsets:
            flux, wind, ticks = run.load(offset)
            indices = np.flatnonzero((ticks < run.split) == self.training)
            if self.training:
                rng.shuffle(indices)
            x = (np.log1p(flux) - a["min"]) / a["range"]
            condition = (wind - np.asarray(w["min"], dtype="f")) / np.asarray(
                w["range"], dtype="f"
            )
            for i in indices:
                yield (
                    torch.from_numpy(x[i, None]),
                    torch.from_numpy(condition[i]),
                    int(ticks[i]),
                )
