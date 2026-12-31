#!/usr/bin/env python3
# D0 至 D2 数据身份和动态范围
# 方法　核对权重及数据指纹、归一化范围和观测约束，可选复现指定样本。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　paper_modif/Second_revision/Model_Diagnostic/stage1_preflight.py

"""Stage 1: read-only D0 input identity / D1 dynamic range / D2 observation audit.

Default run uses NumPy only (no torch or inference). Optional --reproduce runs
six fixed conditional holdouts using the existing benchmark, after the audit
passes. Only one JSON is written. Never prepares new data or changes weights.
Local project-owned pickle/NumPy files are trusted inputs; do not use unknown files.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'paper_modif/Second_revision/Model_Diagnostic/stage1_preflight.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import csv
import hashlib
import json
import math
import pickle
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SECOND = HERE.parent
BATCH = SECOND / "R2-1_R2-2_R2-3_R3-3_R3-4_R3-5"
CROSS = SECOND / "R2-4_R2-8_R3-1"
LEGACY = ROOT / "paper_modif/First_revision/R2-1_R2-3"
DATA = Path("/home/docker/data/private/AuroraData")
sys.path.insert(0, str(BATCH))
from selection_protocol import random_observed_holdouts, assert_no_target_leakage

FIELDS = ("Bx", "By", "Bz", "V", "P")
WIDTHS = (1., 2., 4.)
LAT = np.linspace(50., 90., 80)
MLT = np.linspace(0., 24., 96, endpoint=False)
METHODS = {"conditional_ddpm", "unconditional_ddpm", "ovation_prime",
           "ovation_with_observations", "interpolation"}
EXPECTED_CKPT = {
    "conditional": "875b88edf91ca2a56d7a3041d55f956ca1ff3243bd137a44ef3e534fbce7ed12",
    "unconditional": "8061c33f406e47ff2e793e96473c9d5eec1649bb70e02a1bc570bbcaace4bac3",
}
EXPECTED_CSV_2006 = "3bbfcb81c9dc721cd022266d1ecb2b8726cc5eb57a312d865de5862e45d1e45b"
SEED = 2026

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()

def fingerprint(path):
    path = Path(path)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha(path)}

def mask_sha(mask):
    return hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def describe(values):
    a = np.asarray(values, dtype=np.float64).ravel()
    finite = a[np.isfinite(a)]
    if not len(finite):
        return {"n": int(a.size), "n_finite": 0}
    q = np.quantile(finite, [.5, .9, .95, .99])
    return {"n": int(a.size), "n_finite": int(finite.size),
            "min": float(finite.min()), "mean": float(finite.mean()),
            "p50": float(q[0]), "p90": float(q[1]), "p95": float(q[2]),
            "p99": float(q[3]), "max": float(finite.max())}

def load_norm(path):
    with Path(path).open("rb") as f:
        norm = pickle.load(f)
    a = norm["aurora"]
    lo, span = float(a["min"]), float(a["range"])
    hi = lo + span
    require(np.isfinite([lo, span, hi]).all() and span > 0, "Invalid aurora normalizer")
    require(np.isfinite(np.expm1([lo, hi])).all(), "Nonfinite physical bounds")
    require(hi >= 0, "Negative upper physical flux bound")
    return norm, {"log_min": lo, "log_range": span, "effective_log_max": hi,
                  "physical_min": float(max(0., np.expm1(lo))),
                  "physical_max": float(np.expm1(hi)),
                  "saved_log_max": float(a["max"]) if "max" in a else None}

def range_stats(values, bounds):
    x = np.asarray(values, dtype=np.float64).ravel()
    require(x.size > 0 and np.isfinite(x).all() and np.all(x >= 0),
            "Range statistics need nonempty finite nonnegative observed flux")
    lo, hi = bounds["physical_min"], bounds["physical_max"]
    d = np.maximum(x - hi, 0.)
    lower = np.maximum(lo - x, 0.)
    # Float64 theoretical bounds; tolerance only for counting exceedances.
    tol = 1e-7 * max(1., hi)
    return {"n": int(x.size), "n_above_upper": int(np.count_nonzero(x > hi + tol)),
            "fraction_above_upper": float(np.mean(x > hi + tol)),
            "n_below_lower": int(np.count_nonzero(x < lo - 1e-7 * max(1., lo))),
            "upper_only_rmse_floor": float(np.sqrt(np.mean(d*d))),
            "two_sided_rmse_floor": float(np.sqrt(np.mean((d+lower)**2))),
            "mean_upper_excess": float(np.mean(d)),
            "max_truth": float(x.max()),
            "peak_ratio_ceiling": float(min(1., hi/x.max())) if x.max() > 0 else None}

def normalizer_audit(args, report):
    norms = {}
    for label, path in (("conditional", args.cond_checkpoint),
                        ("unconditional", args.uncond_checkpoint)):
        try:
            entry = fingerprint(path)
            entry["matches_archived_evaluated_bytes"] = entry["sha256"] == EXPECTED_CKPT[label]
            report["checkpoints"][label] = entry
            require(entry["matches_archived_evaluated_bytes"], label + ": checkpoint SHA mismatch")
        except Exception as exc:
            report["blockers"].append(label + " checkpoint: " + str(exc))
    uncond_path = args.uncond_norm if args.uncond_norm.is_file() else args.cond_norm
    report["unconditional_normalizer_fallback"] = uncond_path != args.uncond_norm
    for label, path in (("conditional", args.cond_norm), ("unconditional", uncond_path)):
        try:
            norm, bounds = load_norm(path)
            entry = {"identity": fingerprint(path), "aurora_bounds": bounds}
            if label == "conditional":
                lo = np.asarray(norm["omni"]["min"], dtype=float)
                span = np.asarray(norm["omni"]["range"], dtype=float)
                require(lo.shape == span.shape == (5,), "Conditional OMNI scaler must have five entries")
                require(np.isfinite(lo).all() and np.isfinite(span).all() and np.all(span > 0),
                        "Invalid OMNI scaler bounds")
                entry["omni"] = {field: {"min": float(l), "max": float(l+s), "range": float(s)}
                                 for field,l,s in zip(FIELDS,lo,span)}
            report["normalizers"][label] = entry
            norms[label] = (norm, bounds)
        except Exception as exc:
            report["blockers"].append(label + " normalizer: " + str(exc))
    if report["unconditional_normalizer_fallback"]:
        report["warnings"].append("Legacy benchmark uses conditional scaler fallback for unconditional model; comparison caveat.")
    return norms

def read_refs(path, ids):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    refs, grouped = {}, {}
    for row in rows:
        key = (row["case"], float(row["width_h"]), int(row["rank"]))
        group = grouped.setdefault(key, {})
        require(row["method"] not in group, "Duplicate method/sector: " + str(key))
        group[row["method"]] = row
        if row["method"] == "conditional_ddpm":
            refs[key] = row
    expected = {(case, w, 1) for case in ids for w in WIDTHS}
    require(set(grouped) == expected and set(refs) == expected, "Reference CSV sector keys differ from manifest")
    require(all(set(g) == METHODS for g in grouped.values()), "Reference CSV missing matched methods")
    for key, group in grouped.items():
        base = group["conditional_ddpm"]
        for row in group.values():
            for field in ("center_mlt_h", "holdout_pixels", "coverage"):
                require(abs(float(row[field])-float(base[field])) <= 1e-6,
                        "Method geometry mismatch: " + str(key))
    return refs, grouped

def select_fixed(flux, obs, width, ref):
    seed = int.from_bytes(hashlib.sha256(
        np.asarray(obs, dtype=np.uint8).tobytes() + str(float(width)).encode()
        + str(SEED).encode()).digest()[:8], "little") % (2**32)
    wins = random_observed_holdouts(flux, obs, LAT, MLT, width_h=float(width),
        n_windows=1, band=(60.,80.), min_coverage=.5, min_pixels=20,
        candidate_step_h=.5, seed=seed)
    require(len(wins) == 1, "Cannot recreate original flux-blind sector")
    w = wins[0]
    require(abs(float(ref["center_mlt_h"])-float(w["center_h"])) <= 1e-6,
            "Reference center differs")
    require(int(ref["holdout_pixels"]) == int(w["n_pixels"]), "Reference pixel count differs")
    require(abs(float(ref["coverage"])-float(w["coverage"])) <= 1e-5, "Reference coverage differs")
    target = np.asarray(w["mask"], dtype=bool)
    known = obs & ~target
    supplied = np.where(known, flux, 0.)
    assert_no_target_leakage(flux, known, target, supplied)
    # Structural leakage test: changes to withheld truth cannot change supplied physical input.
    changed = flux.copy()
    changed[target] = 987654.
    require(np.array_equal(supplied, np.where(known, changed, 0.)), "Heldout input leakage")
    require(np.all(target <= obs) and not np.any(known & target), "Invalid target support")
    return target, known

def solar_audit(omni, times, start, end, norms):
    sel = (times >= np.datetime64(start, "ns")) & (times <= np.datetime64(end, "ns"))
    require(sel.any(), "No OMNI records in acquisition")
    arr = np.column_stack([np.asarray(omni[k][sel], dtype=float).reshape(-1) for k in FIELDS])
    require(arr.shape == (int(sel.sum()), 5), "Unexpected OMNI field dimensions")
    finite = np.isfinite(arr)
    require(finite.any(axis=0).all(), "OMNI variable lacks finite observations")
    means = np.nanmean(np.where(finite, arr, np.nan), axis=0)
    require(np.isfinite(means).all(), "Nonfinite interval-mean OMNI")
    ticks = times[sel].astype("datetime64[s]").astype(np.int64)
    out = {"records": int(sel.sum()), "nonfinite_counts": dict(zip(FIELDS, map(int,(~finite).sum(axis=0)))),
           "first_tick": str(times[sel][0]), "last_tick": str(times[sel][-1]),
           "max_internal_gap_s": int(np.max(np.diff(ticks))) if len(ticks)>1 else None,
           "mean_raw": dict(zip(FIELDS,map(float,means)))}
    if "conditional" in norms:
        n = norms["conditional"][0]["omni"]
        raw = (means - np.asarray(n["min"],float))/np.asarray(n["range"],float)
        out["normalized_before_clip"] = dict(zip(FIELDS,map(float,raw)))
        out["clipped_fields"] = [k for k,x in zip(FIELDS,raw) if x < 0 or x > 1]
    return out

def audit_year(year, prepared, reference, omni_path, ova_path, norms, report):
    output = {"cases": [], "errors": [], "warnings": []}
    report["cohorts"][str(year)] = output
    smoke = []
    try:
        manifest_path = prepared / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = manifest["cases"]
        ids = [str(r["case_id"]) for r in records]
        require(manifest["month"] == f"{year}-01", "Wrong manifest month")
        require(len(ids)==12 and len(set(ids))==12, "Expected exactly 12 original acquisitions")
        require(not manifest.get("include_development_figures"), "Development cohort must not enter primary audit")
        require(not any("REV06228" in x or "REV06263" in x for x in ids), "Development orbit in primary cohort")
        output["manifest"] = fingerprint(manifest_path)
        output["reference_csv"] = fingerprint(reference)
        if year == 2006:
            require(output["reference_csv"]["sha256"] == EXPECTED_CSV_2006,
                    "2006 original CSV SHA differs; do not silently substitute results")
        refs, grouped = read_refs(reference, ids)
        output["omni"] = fingerprint(omni_path)
        # Project-owned local data only. No model is loaded by this path.
        omni = np.load(omni_path, allow_pickle=True)
        require(omni.dtype.names and {"utc",*FIELDS}.issubset(omni.dtype.names), "Missing OMNI fields")
        times = np.asarray(omni["utc"],dtype="datetime64[ns]")
        require(not np.isnat(times).any() and np.all(np.diff(times)>np.timedelta64(0,"ns")),
                "OMNI times are not unique and strictly increasing")
        require(ova_path.stem.endswith(f"{year}0101"), "Wrong OVATION start date")
        ova = np.load(ova_path,mmap_mode="r",allow_pickle=False)
        require(ova.ndim==3 and ova.shape[1:]==(80,96), "Wrong OVATION grid shape")
        output["ovation"] = {"file": ova_path.name, "bytes": ova_path.stat().st_size,
                             "shape": list(ova.shape), "full_sha256_computed": False}
        # Source arrays can be large: hash prepared case inputs and small OMNI, not monthly OVATION cube.
        obs_values, known_values, target_values = [], [], []
        for case_idx, row in enumerate(records):
            case = str(row["case_id"])
            try:
                base = prepared / case
                npz = base / (case+"_swath_case.npz")
                meta_path = base / (case+"_metadata.json")
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                with np.load(npz,allow_pickle=False) as a:
                    flux=np.asarray(a["flux_grid"],dtype=np.float32)
                    mask=np.asarray(a["obs_mask"])
                    counts=np.asarray(a["count_grid"])
                    lat=np.asarray(a["mlat_1d"],float)
                    mlt=np.asarray(a["mlt_1d"],float)
                require(flux.shape==mask.shape==counts.shape==(80,96), "Wrong prepared grid shape")
                require(np.isin(mask,[0,1]).all(), "Nonbinary support mask")
                obs=mask.astype(bool)
                require(np.isfinite(counts).all() and np.all(counts>=0) and np.array_equal(obs,counts>0),
                        "Native counts and observation mask disagree")
                require(obs.any() and np.isfinite(flux[obs]).all() and np.all(flux[obs]>=0),
                        "Invalid measured flux")
                require(not np.isfinite(flux[~obs]).any(), "Unobserved grid cells unexpectedly finite")
                require(lat.shape==LAT.shape and mlt.shape==MLT.shape and
                        np.allclose(lat,LAT,rtol=0,atol=1e-6) and np.allclose(mlt,MLT,rtol=0,atol=1e-6),
                        "Grid differs from original benchmark coordinates")
                start=datetime.fromisoformat(meta["acquisition_start"])
                end=datetime.fromisoformat(meta["acquisition_end"])
                require(start==datetime.fromisoformat(row["acquisition_start"]) and
                        end==datetime.fromisoformat(row["acquisition_end"]) and start<end,
                        "Manifest and case time intervals disagree")
                require(start.year==year and start.month==1 and end.year==year and end.month==1,
                        "Acquisition outside original month")
                sol=solar_audit(omni,times,start,end,norms)
                if year==2006:
                    require(not any(sol["nonfinite_counts"].values()), "2006 qualified OMNI interval contains nonfinite ticks")
                if any(sol["nonfinite_counts"].values()) or sol.get("clipped_fields"):
                    output["warnings"].append(case+": OMNI nonfinite ticks or normalized condition clipping")
                ova_start=datetime(year,1,1)
                i0=math.floor((start-ova_start).total_seconds()/60)
                i1=math.ceil((end-ova_start).total_seconds()/60)
                require(0<=i0<=i1<len(ova), "Incomplete OVATION interval")
                require(np.isfinite(ova[i0:i1+1]).all(), "Nonfinite time-matched OVATION values")
                v=flux[obs]
                obs_values.append(v)
                rec={"case":case,"npz_sha256":sha(npz),"metadata_sha256":sha(meta_path),
                     "start":start.isoformat(),"end":end.isoformat(),"duration_minutes":(end-start).total_seconds()/60,
                     "support_n":int(obs.sum()),"support_fraction":float(obs.mean()),
                     "observed_zero_n":int(np.count_nonzero(v==0)),
                     "observed_below_1_n":int(np.count_nonzero(v<1.)),
                     "observed_flux":describe(v),"solar":sol,
                     "ovation_frames":[i0,i1],"holdouts":[]}
                for width_idx,width in enumerate(WIDTHS):
                    ref=refs[(case,width,1)]
                    target,known=select_fixed(flux,obs,width,ref)
                    tv,kv=flux[target],flux[known]
                    target_values.append(tv);known_values.append(kv)
                    g=grouped[(case,width,1)]
                    rec["holdouts"].append({
                        "width_h":width,"center_mlt_h":float(ref["center_mlt_h"]),
                        "coverage":float(ref["coverage"]),"known_n":int(known.sum()),
                        "target_n":int(target.sum()),"target_sha256":mask_sha(target),
                        "target_flux":describe(tv),"known_flux":describe(kv),
                        "reference_rmse":{k:float(r["rmse"]) for k,r in g.items()},
                        "range":{k:{"known":range_stats(kv,b),"target":range_stats(tv,b)}
                                 for k,(_,b) in norms.items()}})
                    if case_idx==0:
                        smoke.append((year,case,width,SEED+case_idx*1000+width_idx*100+10,
                                      flux,known,target,sol,ref))
                output["cases"].append(rec)
            except Exception as exc:
                output["errors"].append(case+": "+str(exc))
        require(len(output["cases"])==12 and all(len(c["holdouts"])==3 for c in output["cases"]),
                "Incomplete original cohort audit")
        output["summary"]={"observed_flux":describe(np.concatenate(obs_values)),
            "pooled_known_flux_over_sectors":describe(np.concatenate(known_values)),
            "pooled_target_flux_over_sectors":describe(np.concatenate(target_values)),
            "n_acquisitions":12,"n_holdouts":36,"range":{}}
        for label,(_,b) in norms.items():
            target_stats=range_stats(np.concatenate(target_values),b)
            known_stats=range_stats(np.concatenate(known_values),b)
            # Match published acquisition-equal mean of sector RMSE, not pooled-pixel RMSE.
            floor=float(np.mean([np.mean([h["range"][label]["target"]["upper_only_rmse_floor"]
                            for h in c["holdouts"]]) for c in output["cases"]]))
            output["summary"]["range"][label]={"observed":range_stats(np.concatenate(obs_values),b),
                "known_pooled":known_stats,"target_pooled":target_stats,
                "event_equal_mean_upper_rmse_floor":floor,
                "note":"Pooled sectors can overlap; counts are descriptive, not independent samples."}
        output["summary"]["geometry_verified_against_csv"]=True
    except Exception as exc:
        output["errors"].append(str(exc))
    if output["errors"]:
        report["blockers"].append(f"{year} original cohort: "+ "; ".join(output["errors"][:5]))
        return []
    return smoke

def audit_polar(path,norms,report):
    result={"source_type":"historical processed gridded flux; not raw or native support"}
    report["polar"]=result
    try:
        # Only inspect exact published case timestamps, no new Polar masking experiment.
        data=np.load(path,allow_pickle=True)
        require(data.dtype.names and {"utc","aurora_image"}.issubset(data.dtype.names),
                "Unexpected processed Polar array fields")
        result["file"]=path.name
        times=np.asarray(data["utc"],dtype="datetime64[s]")
        result["cases"]=[]
        for name,utc in (("Figure4","1996-04-03T02:15:00"),("Figure5","1996-04-01T08:40:00")):
            idx=np.flatnonzero(times==np.datetime64(utc,"s"))
            require(len(idx)==1, name+": exact timestamp missing or duplicated")
            f=np.asarray(data["aurora_image"][idx[0]],dtype=float)
            require(f.shape==(80,96), name+": unexpected grid shape")
            known=np.isfinite(f)&(f>=1.)
            finite=np.isfinite(f)&(f>=0.)
            result["cases"].append({"case":name,"utc":utc,"processed_flux":describe(f[finite]),
                "known_ge_1_n":int(known.sum()),"known_fraction":float(known.mean()),
                "nonfinite_n":int((~np.isfinite(f)).sum()),"negative_n":int((np.isfinite(f)&(f<0)).sum()),
                "range_of_threshold_selected_known":{k:range_stats(f[known],b) for k,(_,b) in norms.items()}})
        result["status"]="processed_cases_checked"
    except Exception as exc:
        result["status"]="not_verified"
        result["reason"]=str(exc)
        report["warnings"].append("Optional Polar audit incomplete; no raw QC/support conclusion.")

def reproduce(args, report, norms, smoke):
    """Small inference gate; reuse legacy conditional predictor without modifying sampler."""
    import importlib.util
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(LEGACY))
    spec=importlib.util.spec_from_file_location("diagnostic_legacy",LEGACY/"ssusi_heldout_benchmark.py")
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    require((old.NUM_INFERENCE_STEPS,old.N_SAMPLE,old.JUMP_LENGTH,old.JUMP_REPEATS)==(300,1,10,10),
            "Legacy sampling constants changed")
    device=old.choose_device(args.device)
    model=old.build_conditional_model(args.cond_checkpoint,device)
    n=norms["conditional"][0]
    rep=report["reproduction"]
    rep.update({"status":"running","device":str(device),"rows":[],"protocol":"first manifest acquisition per year, all 3 widths, original seed"})
    for year,case,width,seed,flux,known,target,solar,ref in smoke:
        raw=np.array([solar["mean_raw"][k] for k in FIELDS],dtype=np.float32)
        # Legacy interval_mean_solar uses float32 nanmean. Recompute directly to avoid roundoff drift.
        prepared=getattr(args,f"prepared_{year}")
        meta=json.loads((prepared/case/(case+"_metadata.json")).read_text(encoding="utf-8"))
        omni=np.load(getattr(args,f"omni_{year}"),allow_pickle=True)
        raw=old.interval_mean_solar(omni,old.as_datetime(meta["acquisition_start"]),old.as_datetime(meta["acquisition_end"]))
        pred=old.run_conditional(model,device,flux,known,old.normalize_solar(raw,n),n,seed=seed)
        require(np.isfinite(pred[target]).all(),"Nonfinite reconstructed target")
        require(np.array_equal(pred[known],flux[known]),"Known pixels not exactly retained")
        rmse=float(old.compute_metrics(flux,pred,target)["rmse"])
        reference=float(ref["rmse"])
        delta=abs(rmse-reference)
        rep["rows"].append({"year":year,"case":case,"width_h":width,"seed":seed,
                            "rmse":rmse,"reference_rmse":reference,"abs_difference":delta,
                            "within_screening_tolerance":delta<=max(1e-4,1e-3*abs(reference))})
    rep["status"]="pass" if len(rep["rows"])==6 and all(r["within_screening_tolerance"] for r in rep["rows"]) else "review_required"
    rep["tolerance_note"]="Screening only: abs delta <= max(1e-4,0.1% reference). Cross-device differences require review; not proof of exact reproduction."
    if rep["status"]!="pass":
        report["blockers"].append("Conditional smoke reproduction differs from archived baseline.")

def self_test():
    b={"physical_min":0.,"physical_max":10.}
    q=range_stats(np.array([0.,5.,15.,20.]),b)
    assert q["n_above_upper"]==2
    assert abs(q["upper_only_rmse_floor"]-math.sqrt(125./4.))<1e-12
    assert q["peak_ratio_ceiling"]==.5
    flux=np.ones((80,96),dtype=np.float32)
    obs=np.ones_like(flux,dtype=bool)
    for width in WIDTHS:
        seed=int.from_bytes(hashlib.sha256(obs.astype(np.uint8).tobytes()+str(width).encode()+str(SEED).encode()).digest()[:8],"little")%(2**32)
        w=random_observed_holdouts(flux,obs,LAT,MLT,width_h=width,n_windows=1,band=(60.,80.),
                                  min_coverage=.5,min_pixels=20,candidate_step_h=.5,seed=seed)[0]
        target,known=select_fixed(flux,obs,width,{"center_mlt_h":w["center_h"],"holdout_pixels":w["n_pixels"],"coverage":w["coverage"]})
        assert not (target&known).any() and np.array_equal(target|known,obs)
    print("Stage 1 synthetic checks passed (no real data or model inference).")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--reproduce",action="store_true",help="Optional six fixed conditional inference checks after static gate")
    p.add_argument("--device",default="auto")
    p.add_argument("--cond-checkpoint",type=Path,default=ROOT/"ckpt/cond/aurora_diff_best.pth")
    p.add_argument("--uncond-checkpoint",type=Path,default=ROOT/"ckpt/uncond/aurora_diff_best.pth")
    p.add_argument("--cond-norm",type=Path,default=ROOT/"ckpt/cond/norm_params.pkl")
    p.add_argument("--uncond-norm",type=Path,default=ROOT/"ckpt/uncond/norm_params.pkl")
    p.add_argument("--prepared-2005",type=Path,default=BATCH/"independent_cases")
    p.add_argument("--reference-2005",type=Path,default=BATCH/"benchmarks/random_primary/metrics_per_holdout.csv")
    p.add_argument("--prepared-2006",type=Path,default=CROSS/"real_2006_01_omni_qualified_inputs")
    p.add_argument("--reference-2006",type=Path,default=CROSS/"real_2006_01_benchmark/metrics_per_holdout.csv")
    for year in (2005,2006):
        omni_name=f"omni_{year}0101_5min"+("_gap_preserving" if year==2006 else "")+".npy"
        p.add_argument(f"--omni-{year}",type=Path,default=DATA/f"omni_real_data/omni_5min/{year}"/omni_name)
        p.add_argument(f"--ovation-{year}",type=Path,default=DATA/f"generated_aurora_data/{year}_omni_aurora"/f"aurora_img_{year}0101.npy")
    p.add_argument("--polar",type=Path,default=DATA/"real_aurora_data_polar/1996/resampled_5min_1996_0405.npy")
    p.add_argument("--output",type=Path,default=HERE/"results/stage1_summary.json")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    try:
        commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    except Exception:
        commit=None
    report={"stage":"D0a/D1/D2 static audit + optional D0b conditional smoke",
            "utc":datetime.now(timezone.utc).isoformat(),"git_commit":commit,
            "script_sha256":sha(Path(__file__)),"numpy_version":np.__version__,
            "checkpoints":{},"normalizers":{},"cohorts":{},"blockers":[],"warnings":[],
            "reproduction":{"status":"not_run"},"limits":[
                "Archived checkpoint hash identifies bytes, not historical training run.",
                "Static mask audit verifies input construction; full prediction invariance is a later inference test.",
                "Polar input is already processed; no native observation mask or pre-QC cutoff inference.",
                "No un-clipped denoiser outputs measured in static run; output-cap floor is theoretical only.",
                "2005 CSV fingerprint recorded, no independently archived expected digest in this script.",
                "D0b conditional smoke only, not full or unconditional inference reproduction."]}
    norms=normalizer_audit(args,report)
    smoke=[]
    for year in (2005,2006):
        print(f"Auditing original {year} cohort...",flush=True)
        smoke+=audit_year(year,getattr(args,f"prepared_{year}"),getattr(args,f"reference_{year}"),
                          getattr(args,f"omni_{year}"),getattr(args,f"ovation_{year}"),norms,report)
    audit_polar(args.polar,norms,report)
    report["static_gate_pass"]=not report["blockers"]
    if args.reproduce and report["static_gate_pass"]:
        try:
            print("Running six original conditional smoke checks...",flush=True)
            reproduce(args,report,norms,smoke)
        except Exception as exc:
            report["reproduction"].update({"status":"failed","error":str(exc)})
            report["blockers"].append("Smoke reproduction: "+str(exc))
    elif args.reproduce:
        report["reproduction"]["status"]="skipped_static_gate_failed"
    report["stage_status"]="blocked" if report["blockers"] else ("static_complete_smoke_pass" if report["reproduction"]["status"]=="pass" else "static_complete_smoke_pending")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_suffix(args.output.suffix+".tmp")
    tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(args.output)
    print(json.dumps({"stage_status":report["stage_status"],"blockers":report["blockers"],
                      "warnings":report["warnings"],"reproduction":report["reproduction"]["status"],
                      "output":str(args.output)},ensure_ascii=False,indent=2))
    if report["blockers"]:
        raise SystemExit(2)

if __name__=="__main__":
    main()
