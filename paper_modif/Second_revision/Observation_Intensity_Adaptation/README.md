# Observation intensity adaptation

The frozen 2006 unconditional DDPM supplies the initial field for all SSUSI adapters. All ten 1997 Polar dates were protected. Polar contributes coverage and guarded reference results only. No supervised Polar fit was possible. Original papers, model files and earlier experiment outputs remain separate.

## Reproduction

Use the annual training environment with PyTorch, torch_npu, scipy, numpy, cdflib, netCDF4, pandas, matplotlib and Pillow. Resolve the existing catalog's local data roots first. Required inputs include both annual runs, the direct satellite products, paper_image cases and predictions, Updated_Models cache, GFZ Kp and local OMNI HRO2 five-minute CDFs. None of those data or weights are distributed here.

Start in this directory. Set B to a fresh private cache directory and OMNI_HRO2_5MIN to the local CDF root. Source the Ascend environment. The two sampling workers use logical devices 0 and 1. Use a fresh cache for a different protocol.

```bash
set -eu
export O="$PWD"
R="$(cd ../../.. && pwd)"
export PYTHONPATH="$O/code:$R:$O/../Updated_Models:$R/paper_image/code"
export B OMNI_HRO2_5MIN OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ASCEND_CACHE_PATH="${B:?}/ascend" MPLCONFIGDIR="$B/mpl"
mkdir -p "$B"/{ascend,mpl,preds,models} figures results
cd "$B"
for p in scan observations support masks; do python -B "$O/code/$p.py"; done
python -B "$O/code/frozen.py" smoke
python -B "$O/code/frozen.py" even & p0=$!
python -B "$O/code/frozen.py" odd & p1=$!
wait "$p0"
wait "$p1"
python -B "$O/code/train_adapter.py" --config "$O/configs/protocol.json"
for p in blind heldout measure statistics_oi figures verify_run; do python -B "$O/code/$p.py"; done
```

## Reading the results

- A is the frozen unconditional model. A1 and A2 fit a global or eight-sector log gain. B uses retained observations and generated flux statistics. C adds the last closed five-minute bin. D adds 30 and 120 minute means. E uses 30 whole-vector derangements with at least two days of separation. M additionally favors similar season and retained coverage. F fixes wind to the training mean. G omits explicit observation statistics but retains generated features. H is the previous conditional model. O, I and R denote direct OVATION, spatial interpolation and periodic residual fusion. X is D with the other high-flux loss weight.
- Flux is in erg cm⁻² s⁻¹. Each case is scored separately before averaging over sampling and training seeds. Peak and gradient ratios are medians across cases. Anomalous overprediction requires a peak above both 10 and twice the true peak in at least half of the draws. Whole and mixed are total variation distances between normalized column profiles and A. Guarded Polar pixels do not share an edge with retained input.
- Summary rows prefixed with all_ preserve prior cohorts irrespective of wind availability. Other rows require valid causal history. The high, control, cross and night05 cohorts are separate. The new night05 test uses geometry-selected 2005 orbits with a 20–04 MLT gap. Day-to-night contrast requires 192 retained day and 192 hidden night pixels. No natural gap contributes truth. Figure 6 uses means over draws and white contours for retained support. The strong-wind example lacks valid history, so only instantaneous and fixed-wind alternatives accompany B.
- S1 through S8 start at midnight and span three hours each. Distance bins r0 through r5 use the nearest observed column. The l bins restrict input latitude to two rows on either side. Bin upper limits are 0.5, 1, 2, 3, 4 and infinity hours. Regions without eligible pixels are omitted. The 60–80° band defines supervision. Ratios above the color range remain in all statistics.
- Paired deltas are first method minus second. Percentage improvement uses the reduction in absolute mean metric relative to the second method. For signed bias, wins compare absolute case bias. Intervals use 10,000 UTC-date cluster resamples. Subgroups are exploratory. Correct wind beating a perturbation alone cannot establish an incremental or causal benefit.
- experiment.json contains the frozen identities, adapter digests, validation results and split summaries. Inventory matrix entries use observations and independent dates. Joint counts require coverage on both axes. Support adds input and target minima and a Polar guard. Available counts apply training eligibility before orbit subsampling. Snapshot and orbit counts do not imply independent storms.
