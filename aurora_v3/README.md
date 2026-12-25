# Aurora V3

Run modules from the Aurora repository root. Python 3.9+, NumPy, SciPy, PyYAML and PyTorch are required. For real inputs use the existing auroramaps, cdflib, numba and aacgmv2 environment. Ascend needs the matching torch_npu and toolkit environment. Only load trusted checkpoints and the reviewed local OVATION coefficients.

## Inputs

Set environment variables outside Git.

- AURORA_CORPUS points to the parent of 5b_full_qc and 6a_expanded_corpus. Their development manifest.jsonl files and individual gridded SSUSI NPZs are read-only. All ambiguous case IDs are excluded. Training uses Feb–Dec 2006 and 2010–14, validation uses 2007 and 2015. A subset can be selected in data.train_years and data.validation_years. Never include reserved months.
- AURORA_OMNI points to HRO2 five-minute monthly CDFs, optionally under year directories. No extra propagation shift. The five fields are BX_GSE, BY_GSM, BZ_GSM (nT), flow_speed (km/s), Pressure (nPa). AL, AU and SYM-H are in nT. Histories end at the last tick at or before the midpoint. The mean protocol uses the entire acquisition retrospectively.
- AURORA_OVATION is a dedicated output root outside Git. Keep one production data version per root. Each chunk has a SHA-256 sidecar, UTC and driver provenance, validity, grid and raw physical flux. Invalid rows have NaN flux and reasons. Repeat the identical command to retry. Use a new root after changing source data or generator versions. Incomplete runs must be reviewed before production use.
- AURORA_RUNS points to an external run root. AURORA_P0 and AURORA_BASE point to trained P0 and deterministic checkpoints for M3A and M5. Smoke dependencies are temporary random interface fixtures.

## Verification

```sh
python -m unittest aurora_v3.tests.test_core aurora_v3.tests.test_pipeline -v
o=aurora_v3/configs/data/ovation.yaml
python -m aurora_v3.scripts.generate_ovation --config "$o" --self-test
python -m aurora_v3.scripts.generate_ovation --config "$o" --preflight
python -m aurora_v3.scripts.generate_ovation --config "$o" --smoke
c=aurora_v3/configs/experiments/m1_observation.yaml
python -m aurora_v3.train --config "$c" --check-config
python -m aurora_v3.train --config "$c" --dry-run --device cpu
python -m aurora_v3.train --config "$c" --smoke --device npu:0
```

Self-test uses synthetic fields. Generator smoke uses configured development UTC anchors plus three complete acquisitions. Training smoke uses at most three train records and two validation records and one update. Dry-run requires actual dependencies and uses the smoke data pool without an update. Formal training ignores smoke chunks.

## Production settings

The example generation interval is just one month. Set a half-open UTC range per generation job. Use continuous + instantaneous for P0. Use acquisition_matched + acquisition_mean_ec for M3B, averaging per-tick Newell coupling before a single midpoint evaluation. historical_weighted_ec uses research weights at five-minute intervals, oldest first. Run generation with --run only after review. Generate each required train and validation year before training. Failures are recorded and lead to nonzero exit status.

The upstream Prime 2010 implementation uses NH seasonal weights and averages N/S estimates on an NH grid. The product is diffuse + monoenergetic electron energy flux in erg cm^-2 s^-1 by repository convention. Wave is excluded due to an upstream warning. No ions. The upstream implementation has its own coefficient location. V3 verifies implementation and pickle hashes before constructing estimators. The target grid is latitude first, 50–90 degrees inclusive by 80 and MLT 0–23.75 by 96. Duplicate 0/24 endpoints are averaged before periodic interpolation.

For training use python -m aurora_v3.train --config CONFIG. Each experiment YAML inherits base.yaml or another experiment. Paths in extends and checkpoint.base_config are relative to their YAML file. Other paths are relative to the working directory. Place local overrides in *.local.yaml and choose a new experiment.name each time. All defaults are initial research settings.

- P0 learns hidden geometry on simulated fields. M0 matches the V2 Stage 6a local U-Net and log MSE. M1 uses wider sectors and distance/coverage. M2 adds known-only context, cross-attention, occurrence, positive intensity and structure. M3A transfers geometry from P0 using only known SSUSI. M3B joins matched prior geometry and reports paired counts. M4 adds history. M5 reads the deterministic input configuration from checkpoint.base_config, including its feature order, masking and conditioning. Its denoiser receives the base prediction, observations, query and noisy residual. The base is frozen.
- Mask widths and weights are paired lists. Center -1 samples dynamically, a fixed hour enables nested sectors. Mask counters report the realized mix. Distance balancing and high weighting affect pixel flux terms. Geometry uses complete 60–80 degree support, peak threshold and four-column increments with five valid columns. Regional loss is absolute integrated bias divided by supervised area. All-zero/unsupported profiles give zero structural counts.
- Set model.attention to none, self or cross. Set model.geometry to none with observation_only, or known/matched with gated_fusion or concatenation. Freeze named modules such as geometry.layers.0 or use training.geometry_lr_factor. For M4 use history with any supported field subset, mean with [Bx, By, Bz, Vsw, Pdyn], or none. The V2 grid files do not provide pixel timestamps. The optional time/time_valid pair needs independently supplied per-pixel offsets in seconds.
- checkpoint.pretrained initializes a new deterministic run. Resume the same configuration from an epoch boundary with --resume RUN/latest.pt. Each run retains resolved.yaml, metrics.jsonl, best.pt and latest.pt. AdamW, gradient clipping, accumulation, scheduler, patience and optional NPU AMP are controlled by training. Use training.balance_losses for optional deterministic calibration on training batches. M5 calibrates residual RMS when diffusion.scale is zero.
- For inference call train.load_inference on a trusted V3 checkpoint. Use data.inputs with the returned base config, known flux and K. The optional query mask must be disjoint from K. Supply matched geometry or normalized activity plus its validity channels when required. Batch the dictionary, move tensors to device, then call models.infer. Known flux is preserved exactly. Unrequested unknowns are NaN. The output includes physical members, mean, standard deviation and 5/50/95 percentiles. No target is required.
