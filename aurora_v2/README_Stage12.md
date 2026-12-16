# Stage 12 — frozen reconstruction of original observation gaps (SSUSI + Polar)

## Scope and fixed protocol

- **No training, new normalization, or calibration fit.** No 2009 data, no artificial holdout in this deployment experiment.
- SSUSI F16: 20 fixed Stage 10 illustration acquisitions (12 months of 2008 and January–August 2016, one case per available month). All Stage 10 example NPZs and the final report are checked against the delivered evidence archive. Restore Stage 10's 4h artificial holdout: original valid support is `S = known | query`. The new model input is the original valid measurement on S, and the reconstruction target is `U = ~S` over 80 × 96 (50–90° MLAT; 0–23.75 h MLT). Valid zero-valued observations remain constraints. Outside S includes both instrument no-coverage and QC-excluded cells; these categories cannot be separated from the Stage 10 artifact.
- Polar UVI: the two fixed manuscript examples (case times and expected counts in the private manifest). **Default is the historical processed-data constraint rule flux >= 1**, verified against the archived counts in the private manifest. This is NOT real coverage; low-intensity pixels are not necessarily unobserved. Historical grid coordinates were not verified independently; index-aligned to the canonical model grid as a legacy exploratory comparison. The processed map may also contain earlier upper-threshold screening. It is not a ground-truth map.
- For true Polar original-gap reconstruction, supply the actual coverage/quality mask and calibrated, non-thresholded flux as an NPZ (see below). The two case times remain fixed. Explicit provenance is mandatory; the script cannot independently establish the instrument meaning of a supplied mask.
- OVATION: authenticated OVATION diffuse + mono electron energy flux, computed at the acquisition midpoint with the mean of instantaneous Newell coupling values from matched OMNI 5-minute ticks. For Polar, use the exact single UTC. This is an event-specific baseline, not a retrospective monthly OVATION average or observed truth. The raw OVATION and observation-overlaid OVATION are both saved; they are identical in the gaps.
- V1: original authenticated conditional DDPM checkpoint + authenticated training normalization (same checkpoint on both sensors), using existing 300-step RePaint settings (n_sample=1, jump=10, repeat=10), frozen weights. Known measurements restored exactly in physical units after denormalization. V1 is the OVATION-distribution prior model conditioned on solar wind and observations; it does not receive the actual comparison OVATION map as an image input. This is not a claim that the historical Figure4/5 run used precisely the same checkpoint/scaler.
- C1: frozen Stage 7 direct U-Net (log flux + mask + fixed coordinates), applied to original gaps. No event-specific OVATION/OMNI input.
- V2: frozen Stage 9 residual diffusion around C1, using the final Stage 10 configuration: 10 sampling steps, 64 samples, raw ensemble mean for point reconstruction, unchanged calibrated ensemble for probabilistic mean and 80% predictive interval (10th/90th percentiles). It does not receive event-specific OVATION or solar wind input. Calibration learned on artificial holdouts does not establish valid coverage in native gaps.
- All reconstructed maps preserve every valid observed pixel exactly (not a measure of predictive accuracy). All methods use exactly the same constraints per case. V1/OVATION require actual solar input: raw complete OMNI intervals for SSUSI; Polar accepts a clearly recorded fallback to the historical embedded processed solar vector at the exact timestamp, if raw CDFs unavailable/invalid. No fabricated or interpolated values. If the solar input is unavailable, C1/V2 still run and the comparison is flagged partial.
- Unknown cells have no reference truth. **No gap RMSE/MAE/CRPS/coverage, no accuracy ranking.** Compare spatial morphology, auroral oval completeness, discontinuities, new-gap flux distributions, model disagreement, and estimated V2 spread. Raw OVATION-vs-observed error is an agreement diagnostic only on S. Polar application is cross-instrument exploration, not independent validation of the accuracy of its inferred gap pixels.

## Server commands (existing Stage 10 Python/NPU environment)

```bash
cd /path/to/Aurora_DDPM_total
export AURORA_STAGE12_MANIFEST=/path/outside/repository/stage12_private_manifest.json

# lightweight mask, physical-overlay, diagnostics and plotting tests
python aurora_v2/scripts/stage12_natural_gap.py --self-test

# validate all source files, fingerprints, natural masks and solar inputs without loading weights
python -u aurora_v2/scripts/stage12_natural_gap.py --preflight

# two cases: first fixed SSUSI and first Polar; V1 full sampler; V2 4 steps/4 draws ONLY
python -u aurora_v2/scripts/stage12_natural_gap.py --smoke --device npu:0

# formal fixed experiment: all 20 SSUSI + two Polar historical-proxy cases
python -u aurora_v2/scripts/stage12_natural_gap.py --run-test --device npu:0
```

The private manifest contains the original authenticated source/checkpoint/case fingerprints and local source paths; keep it outside the repository. No manifest is required for --self-test, but all preflight/smoke/formal runs require it. All fingerprint checks remain mandatory; never construct expected hashes from the inputs being checked. Use the same environment in which Stage 10 succeeded (torch, torch_npu, cdflib, matplotlib and existing repository dependencies). For CUDA use `--device cuda:0`. Output directories are newly created and never overwritten: under the manifest data root's aurora_v2 subdirectory, `stage12_natural_gap_preflight`, `stage12_natural_gap_smoke`, and `stage12_natural_gap_frozen`. Use a separate `--output-root /.../stage12_retry_01` if rerunning. For SSUSI or Polar separately: `--sensor SSUSI` or `--sensor Polar`. V1's repaint sampler can be relatively slow; total runtime is hardware dependent. If preflight reports `preflight_partial_solar`, inspect the solar manifest rather than silently substituting solar input. If it reports `blocked`, inspect errors and traceback before rerun. Full jobs return exit code 2 for an incomplete comparison, 1 for a fatal setup error. The diagnostic report is still saved.

## Actual Polar coverage mode

The historic archive path defaults to:
`<manifest data root>/real_aurora_data_polar/1996/resampled_5min_1996_0405.npy`.
The existing archive is a trusted local legacy pickle-containing NPY. Preflight reports the actual archive field names; do not derive a coverage mask from flux >= 1, flux > 0, or finite pixels without verifying the original product's documented flags.

When true calibrated Polar flux and coverage/quality flags have been identified, create an NPZ with:
- `utc`: two ISO UTC timestamps or numpy datetime64s, unique, matching the manuscript case times exactly;
- `flux`: shape (N,80,96), electron energy flux in erg cm^-2 s^-1, with valid zeros retained; outside observed may be NaN or fill values (ignored).
- `observed`: shape (N,80,96), boolean or integer 0/1, from **true coverage and measurement validity**, not brightness.
- `mlat`: shape (80,), ascending `np.linspace(50,90,80)`; `mlt`: shape (96,), `np.arange(96)*.25`. Use verified source coordinate mapping/regridding (do not just attach these coordinates to an incompatible array).
- Optional `solar`: shape (N,5), [Bx GSE, By GSM, Bz GSM, V, pressure] from exactly corresponding UTC, in nT, km/s, nPa; used only if raw OMNI unavailable/invalid. Document its provenance.

Example after verifying source arrays (not a synthetic mask):

```python
np.savez_compressed("polar_native_1996.npz",
    utc=verified_utc, flux=calibrated_flux, observed=verified_coverage_and_qc,
    mlat=verified_mlat, mlt=verified_mlt)
```

Then run (replace the file path/provenance with actual values):

```bash
python -u aurora_v2/scripts/stage12_natural_gap.py --run-test --device npu:0 \
  --sensor Polar \
  --polar-native-npz /path/to/polar_native_1996.npz \
  --polar-native-provenance 'Product, coverage/quality fields and documented gridding; no brightness mask' \
  --output-root /path/outside/repository/stage12_polar_native
```

Use `--preflight` instead of `--run-test` and a distinct output-root for the native-data preflight.

## Deliverables

Each run writes `stage12_summary.json` (status, fingerprints, all case IDs, mask counts, solar source, diagnostic statistics, individual failure reasons). Non-preflight runs also write `SSUSI/*.npz`, `SSUSI/*.png`, `Polar/*.npz`, `Polar/*.png` and `Stage12_Evidence.zip` (summary, per-case arrays and comparisons, no weights). Send back that ZIP for analysis. Figures share a case-specific physical color scale, a separate uncertainty-width scale, white dashed known/gap boundary, and explicit proxy/natural labels. No predicted cell is silently replaced with archived hidden truth.

Run verification in preparation environment: Python syntax, synthetic masks (including valid zero), exact observation overlay, diagnostics and figure generation passed. The private manifest retains the original, previously authenticated 20-case hashes and support checks; actual real-data preflight and inference must be run on the research server. Full checkpoint and accelerator inference are not executed in the preparation environment and must be checked on the research server.
