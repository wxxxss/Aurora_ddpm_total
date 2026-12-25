"""Offline input-path checks. A V2-style temporary corpus, no satellite files."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import default_collate

from ..config import BASE, load
from ..data import LAT2, MLT2, prepare, sector
from ..io import LAT, MLT, sha
from ..scripts.generate_ovation import DEFAULT, chunks, config
from ..train import run


class Pipeline(unittest.TestCase):
    def test_local(self):
        class Component:
            def get_flux_for_time(self, dt, ec):
                return LAT2, MLT2, np.exp(-(((LAT2 - 70) / 2) ** 2))

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sub = root / "5b_full_qc"
            sub.mkdir()
            g = Component().get_flux_for_time(None, None)[2].astype("f")
            valid = np.ones(g.shape, bool)
            valid[:12] = False
            g[~valid] = np.nan
            entries = []
            for y, role in [(2006, "train"), (2007, "validation")]:
                month = str(y) + "-02"
                name = "case" + str(y)
                path = sub / role / month / (name + ".npz")
                path.parent.mkdir(parents=True)
                np.savez(
                    path,
                    flux=g,
                    observed=valid,
                    native_count=valid.astype(int),
                    mlat=LAT,
                    mlt=MLT,
                    holdout=np.stack([sector(0, w, True) for w in [1, 2, 4]]),
                )
                entries.append(
                    dict(
                        case=name,
                        role=role,
                        month=month,
                        start=month + "-01T12:00:00",
                        end=month + "-01T13:00:00",
                        qc_status="pass",
                        solar_status="raw_complete",
                        npz=str(path.relative_to(sub)),
                        npz_sha256=sha(path),
                    )
                )
            (sub / "manifest.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in entries)
            )
            c = load(BASE)
            c["data"].update(
                train_years=[2006], validation_years=[2007], corpus=temp, ovation=temp
            )
            train, val, *_ = prepare(c)
            a = train[0]
            b = val[0]
            val.epoch = 5
            assert np.array_equal(val[0][2], b[2])
            assert default_collate([a])[0]["x"].shape == (1, 7, 80, 96)
            with patch(
                "aurora_v3.scripts.generate_ovation.drive",
                return_value=(1.0, dict(cdf={})),
            ):
                for mode in ["continuous", "acquisition_matched"]:
                    conf = dict(config(DEFAULT), output=temp, mode=mode)
                    list(
                        chunks(
                            conf,
                            train.rows + val.rows,
                            [Component(), Component()],
                            True,
                        )
                    )
            for prefix in ["m0", "m1", "m2", "m3b", "p0"]:
                current = load(
                    next((BASE.parent / "experiments").glob(prefix + "*.yaml"))
                )
                current["data"].update(
                    train_years=[2006],
                    validation_years=[2007],
                    corpus=temp,
                    ovation=temp,
                )
                run(current, torch.device("cpu"), root, dry=True)


if __name__ == "__main__":
    unittest.main()
