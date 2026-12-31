#!/usr/bin/env python3
# D3、D4 采样器敏感性
# 方法　固定八个诊断扇区，在相同条件下比较不同采样设置，报告探索性差异。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　paper_modif/Second_revision/Model_Diagnostic/stage2_sampler_diagnostic.py

"""D3/D4 controlled sampler screening. No training, no changes to original modules.
Only output: stage2_summary.json (atomic updates after each run).
Uses eight existing primary holdouts, intentionally including two difficult
acquisitions. All results are exploratory, not independent performance claims.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'paper_modif/Second_revision/Model_Diagnostic/stage2_sampler_diagnostic.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import stage1_preflight as s1

# Fixed before seeing any stage 2 output. Use the same original seeds.
CASE_PLAN = {2005: ("F16_2005002T060158_REV06237","F16_2005017T180616_REV06456"),
             2006: ("F16_2006002T055408_REV11393","F16_2006017T143452_REV11610")}
WIDTHS = (1.,4.)
# t_T is number of consecutive schedule indices, not accelerated sampling.
# Scale = 1: use the SAME initial epsilon as legacy, but unscaled on missing pixels.
# This isolates the amplitude of noise rather than a different noise draw.
ARMS = [
    ("A0_legacy",300,"forward_zero",10),
    ("A1_T300_unit_noise",300,"unit_noise",10),
    ("A2_T1000_forward_zero",1000,"forward_zero",10),
    ("A3_T300_no_jump",300,"forward_zero",1),
    ("A4_T300_unit_no_jump",300,"unit_noise",1),
    ("A5_T1000_no_jump",1000,"forward_zero",1),
]
EXPECTED_NORMALIZER = "da43f1d561e97c9e2e120122c124459d22e746d15516e4511260541566427b46"
HERE = Path(__file__).resolve().parent

def require(condition,message):
    s1.require(condition,message)

def write_report(path,report):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def safe_ratio(a,b):
    return float(a/b) if b>0 and math.isfinite(a/b) else None

def edge_diffs(a, mask):
    # Only adjacent pairs within the target support. Periodic MLT, not latitude.
    # Raw grid-edge differences, not a physical distance-normalized gradient.
    mlat=mask[1:] & mask[:-1]
    mlt=mask & np.roll(mask,-1,axis=1)
    latdiff=(a[1:]-a[:-1])[mlat]
    mltdiff=(np.roll(a,-1,axis=1)-a)[mlt]
    return np.concatenate([latdiff,mltdiff])

def metrics(truth,pred,target):
    t=truth[target].astype(np.float64)
    p=pred[target].astype(np.float64)
    require(t.size>0 and np.isfinite(t).all() and np.isfinite(p).all(),"Nonfinite target prediction")
    require(np.max(np.abs(p))<1e140,"Prediction exceeds safe numerical range")
    e=p-t
    g=edge_diffs(truth.astype(float),target)
    h=edge_diffs(pred.astype(float),target)
    peak=float(np.max(t))
    pq95=float(np.quantile(p,.95))
    tq95=float(np.quantile(t,.95))
    pq99=float(np.quantile(p,.99))
    tq99=float(np.quantile(t,.99))
    # MLAT/MLT grid cell area proxy proportional to cos(MLAT). Evaluate only target support.
    # No claim of a global energy budget or calibrated physical surface area.
    w=np.broadcast_to(np.cos(np.deg2rad(s1.LAT))[:,None],target.shape)[target]
    wt=float(np.sum(w*t)); wp=float(np.sum(w*p))
    high=t>=1.
    over=t>8.940529639942783
    quiet=t<0.1
    return {
        "rmse":float(np.sqrt(np.mean(e**2))),
        "mae":float(np.mean(np.abs(e))),"bias":float(np.mean(e)),
        "truth_peak":peak,"pred_peak":float(np.max(p)),
        "peak_ratio":safe_ratio(float(np.max(p)),peak),
        "truth_p95":tq95,"pred_p95":pq95,"p95_ratio":safe_ratio(pq95,tq95),
        "truth_p99":tq99,"pred_p99":pq99,"p99_ratio":safe_ratio(pq99,tq99),
        "n_edges":int(g.size),
        "mean_abs_grid_gradient_ratio":safe_ratio(float(np.mean(np.abs(h))),float(np.mean(np.abs(g)))) if g.size else None,
        "area_weighted_flux_ratio":safe_ratio(wp,wt),
        "n_truth_ge_1":int(high.sum()),
        "rmse_truth_ge_1":float(np.sqrt(np.mean(e[high]**2))) if high.any() else None,
        "bias_truth_ge_1":float(np.mean(e[high])) if high.any() else None,
        "n_truth_above_cap":int(over.sum()),
        "rmse_truth_above_cap":float(np.sqrt(np.mean(e[over]**2))) if over.any() else None,
        "n_truth_lt_point1":int(quiet.sum()),
        "rmse_truth_lt_point1":float(np.sqrt(np.mean(e[quiet]**2))) if quiet.any() else None,
    }

def analyze_raw(raw,truth,known,target,norm,old):
    require(raw.shape==truth.shape and np.isfinite(raw).all(),"Invalid raw output")
    x=raw[target]
    clip=np.clip(raw,0.,1.)
    pred=np.clip(old.denormalize_aurora(clip,norm),0.,None)
    pred[known]=truth[known]
    require(np.array_equal(pred[known],truth[known]),"Known pixels not preserved")
    m=metrics(truth,pred,target)
    m["legacy_rmse"]=float(old.compute_metrics(truth,pred,target)["rmse"])
    a=norm["aurora"]
    # Remove upper clipping only, retain nonnegative physical flux.
    # Float64 for the diagnostic so extrapolation overflow is explicitly reported.
    z=np.maximum(raw.astype(np.float64),0.)*float(a["range"])+float(a["min"])
    out={"normalized_target":s1.describe(x),
         "target_above_1_n":int(np.count_nonzero(x>1.)),
         "target_below_0_n":int(np.count_nonzero(x<0.)),
         "target_above_1_fraction":float(np.mean(x>1.)),
         "clipped":m,"unclipped_upper":None}
    if np.max(z[target])>math.log(1e140):
        out["unclipped_status"]="unsafe_extrapolation"
    else:
        # Only target and known pixels are needed for scoring.
        raw_phys=np.zeros_like(truth,dtype=np.float64)
        raw_phys[target]=np.maximum(np.expm1(z[target]),0.)
        raw_phys[known]=truth[known]
        out["unclipped_upper"]=metrics(truth,raw_phys,target)
        out["unclipped_status"]="finite_diagnostic_not_validated"
    return out

def sample_probe(model,image,mask,solar,t_T,init,r,torch):
    # Copy legacy sample's exact sequence of RNG calls and transitions for A0.
    # Reuse original step and addNoiseFromXt, without altering source files.
    times=model.get_inference_schedule(t_T=t_T,n_sample=1,jump_len=10,jump_n_sample=r)
    require(times[0]==t_T-1 and times[-1]==-1,"Unexpected schedule endpoints")
    require(all(abs(a-b)==1 for a,b in zip(times[:-1],times[1:])),"Nonadjacent legacy schedule")
    mask=(mask.to(device=image.device)>0.5).to(dtype=image.dtype)
    image=torch.where(mask.bool(),image,torch.zeros_like(image))
    unused_initial=torch.randn_like(image,device=image.device,dtype=torch.float32)
    x_known_T,epsilon=model.add_noise(image,times[0])
    if init=="unit_noise":
        x_t=mask*x_known_T+(1-mask)*epsilon
    elif init=="forward_zero":
        x_t=x_known_T
    else:
        raise ValueError("Unknown initialization "+init)
    del unused_initial
    image=image.to(image.device,dtype=torch.float32)
    # Measure actual U-Net call count (legacy step bypasses t==0).
    count=0
    def hook(module,inputs,output):
        nonlocal count
        count+=1
    handle=model.generator.register_forward_hook(hook)
    last_zero_state=None
    try:
        for t_last,t_cur in zip(times[:-1],times[1:]):
            if t_cur<t_last:
                if t_last==0 and t_cur==-1:
                    last_zero_state=x_t.clone()
                tt=torch.tensor([t_last]*image.shape[0],device=image.device,dtype=torch.long)
                x_t=model.step(tt,x_t,image,mask,solar)
            else:
                new_t=t_last+1
                x_known_new,_=model.add_noise(image,new_t)
                x_t_noised=model.addNoiseFromXt(x_t,new_t)
                x_t=mask*x_known_new+(1-mask)*x_t_noised
    finally:
        handle.remove()
    x_t=mask*image+(1-mask)*x_t
    expected=sum(int(b<a and a>0) for a,b in zip(times[:-1],times[1:]))
    require(count==expected,"Unexpected U-Net call count")
    return x_t,last_zero_state,{"start_index":times[0],
        "alpha_bar_start":float(model.alphas_cumprod[times[0]].item()),
        "schedule_transitions":len(times)-1,
        "forward_transitions":sum(int(b>a) for a,b in zip(times[:-1],times[1:])),
        "actual_unet_calls":count}

def sync(device,torch):
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    elif device.type=="npu" and hasattr(torch,"npu"):
        torch.npu.synchronize()

def load_legacy():
    sys.path.insert(0,str(s1.ROOT))
    sys.path.insert(0,str(s1.LEGACY))
    spec=importlib.util.spec_from_file_location("diagnostic_legacy",s1.LEGACY/"ssusi_heldout_benchmark.py")
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    return old

def load_plan(args,stage1,old,norm):
    data=[]
    for year,ids in CASE_PLAN.items():
        cohort=stage1["cohorts"][str(year)]
        prep=getattr(args,f"prepared_{year}")
        refpath=getattr(args,f"reference_{year}")
        omnipath=getattr(args,f"omni_{year}")
        require(s1.sha(prep/"manifest.json")==cohort["manifest"]["sha256"],"Manifest changed since stage1")
        require(s1.sha(refpath)==cohort["reference_csv"]["sha256"],"Historical CSV changed since stage1")
        require(s1.sha(omnipath)==cohort["omni"]["sha256"],"OMNI changed since stage1")
        manifest=json.loads((prep/"manifest.json").read_text(encoding="utf-8"))
        ordered=[str(x["case_id"]) for x in manifest["cases"]]
        refs,_=s1.read_refs(refpath,ordered)
        omni=np.load(omnipath,allow_pickle=True)
        for case in ids:
            index=ordered.index(case)
            row=next(c for c in cohort["cases"] if c["case"]==case)
            npz=prep/case/(case+"_swath_case.npz")
            meta=prep/case/(case+"_metadata.json")
            require(s1.sha(npz)==row["npz_sha256"] and s1.sha(meta)==row["metadata_sha256"],"Prepared input changed: "+case)
            arrays,metadata=old.load_case(prep,case)
            flux=np.asarray(arrays["flux_grid"],dtype=np.float32)
            obs=np.asarray(arrays["obs_mask"],dtype=bool)
            raw_solar=old.interval_mean_solar(omni,old.as_datetime(metadata["acquisition_start"]),
                                             old.as_datetime(metadata["acquisition_end"]))
            solar=old.normalize_solar(raw_solar,norm)
            for width in WIDTHS:
                ref=refs[(case,width,1)]
                target,known=s1.select_fixed(flux,obs,width,ref)
                h=next(h for h in row["holdouts"] if h["width_h"]==width)
                require(s1.mask_sha(target)==h["target_sha256"],"Target mask fingerprint mismatch")
                seed=s1.SEED+index*1000+s1.WIDTHS.index(width)*100+10
                data.append({"year":year,"case":case,"width":width,"seed":seed,
                             "flux":flux,"known":known,"target":target,"solar":solar,
                             "reference_rmse":float(ref["rmse"]),
                             "reference_methods":h["reference_rmse"],
                             "target_sha256":h["target_sha256"],
                             "known_above_cap_n":h["range"]["conditional"]["known"]["n_above_upper"]})
    require(len(data)==8,"Expected eight fixed original sectors")
    return data

def run_one(d,arm,model,norm,old,device,torch):
    name,t_T,init,r=arm
    flux,known,target=d["flux"],d["known"],d["target"]
    supplied=np.where(known,flux,0.).astype(np.float32)
    x=old.normalize_aurora(supplied,norm)
    image=torch.from_numpy(x[None,None]).to(device=device,dtype=torch.float32)
    mask=torch.from_numpy(known.astype(np.float32)[None,None]).to(device)
    solar=torch.from_numpy(d["solar"][None]).to(device=device,dtype=torch.float32)
    old.set_seed(d["seed"],device)
    sync(device,torch)
    start=time.perf_counter()
    with torch.no_grad():
        raw,last_zero,info=sample_probe(model,image,mask,solar,t_T,init,r,torch)
        sync(device,torch)
        elapsed=time.perf_counter()-start
        out=analyze_raw(raw.detach().cpu().numpy()[0,0],flux,known,target,norm,old)
        # Probe terminal t=0 handling separately on baseline trajectory.
        # This is a one-step sensitivity diagnostic, NOT a corrected full sampler.
        terminal=None
        if name=="A0_legacy":
            require(last_zero is not None,"No terminal state")
            x0=torch.where(mask.bool(),image,torch.zeros_like(image))
            t0=torch.zeros((image.shape[0],),device=device,dtype=torch.long)
            known_t0,_=model.add_noise(x0,t0)
            current=mask*known_t0+(1-mask)*last_zero
            eps=model(current,t0,solar)
            abar=model.alphas_cumprod[0].to(device=device,dtype=image.dtype)
            estimate=(current-torch.sqrt(1-abar)*eps)/torch.sqrt(abar)
            estimate=mask*x0+(1-mask)*estimate
            terminal=analyze_raw(estimate.detach().cpu().numpy()[0,0],flux,known,target,norm,old)
    reference=d["reference_rmse"]
    rmse=out["clipped"]["legacy_rmse"]
    return {"arm":name,"year":d["year"],"case":d["case"],"width_h":d["width"],
            "seed":d["seed"],"target_sha256":d["target_sha256"],"target_n":int(target.sum()),
            "known_above_cap_n":d["known_above_cap_n"],
            "reference_rmse":reference,"reference_methods":d["reference_methods"],
            "runtime_s":elapsed,"schedule":info,"output":out,
            "terminal_t0_probe":terminal,
            "baseline_reproduction_pass":bool(abs(rmse-reference)<=max(1e-4,1e-3*abs(reference))) if name=="A0_legacy" else None}

def summarize(rows):
    result={}
    base={(r["case"],r["width_h"]):r for r in rows if r["arm"]=="A0_legacy"}
    for name,_,_,_ in ARMS:
        group=[r for r in rows if r["arm"]==name]
        if not group:
            continue
        pairs=[(r,base[(r["case"],r["width_h"])]) for r in group if (r["case"],r["width_h"]) in base]
        result[name]={"n_sectors":len(group),
            "mean_rmse":float(np.mean([r["output"]["clipped"]["rmse"] for r in group])),
            "mean_mae":float(np.mean([r["output"]["clipped"]["mae"] for r in group])),
            "mean_bias":float(np.mean([r["output"]["clipped"]["bias"] for r in group])),
            "mean_runtime_s":float(np.mean([r["runtime_s"] for r in group])),
            "mean_paired_rmse_delta_vs_A0":float(np.mean([r["output"]["clipped"]["rmse"]-b["output"]["clipped"]["rmse"] for r,b in pairs])) if pairs else None,
            "wins_vs_A0":sum(r["output"]["clipped"]["rmse"]<b["output"]["clipped"]["rmse"] for r,b in pairs),
            "n_raw_above_1":sum(r["output"]["target_above_1_n"] for r in group),
            "n_target_pixels":sum(r["target_n"] for r in group),
            "n_finite_unclipped":sum(r["output"]["unclipped_upper"] is not None for r in group)}
        for field in ("peak_ratio","p95_ratio","p99_ratio","mean_abs_grid_gradient_ratio",
                      "area_weighted_flux_ratio","rmse_truth_ge_1","rmse_truth_lt_point1"):
            vals=[r["output"]["clipped"][field] for r in group if r["output"]["clipped"][field] is not None]
            result[name]["mean_"+field]=float(np.mean(vals)) if vals else None
            result[name]["n_"+field]=len(vals)
    return result

def self_test():
    a=np.zeros((80,96),dtype=float); a[20,0]=1.;a[20,95]=2.
    m=np.zeros_like(a,dtype=bool);m[20,0]=m[20,95]=True
    g=edge_diffs(a,m)
    assert len(g)==1 and abs(g[0])==1.
    q=metrics(a,a.copy(),m)
    assert q["rmse"]==0 and q["peak_ratio"]==1 and q["mean_abs_grid_gradient_ratio"]==1
    assert safe_ratio(1.,0.) is None
    print("Stage 2 metric checks passed (synthetic only).")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--device",default="auto")
    p.add_argument("--stage1",type=Path,default=HERE/"results/stage1_summary.json")
    p.add_argument("--output",type=Path,default=HERE/"results/stage2_summary.json")
    p.add_argument("--cond-checkpoint",type=Path,default=s1.ROOT/"ckpt/cond/aurora_diff_best.pth")
    p.add_argument("--cond-norm",type=Path,default=s1.ROOT/"ckpt/cond/norm_params.pkl")
    p.add_argument("--prepared-2005",type=Path,default=s1.BATCH/"independent_cases")
    p.add_argument("--reference-2005",type=Path,default=s1.BATCH/"benchmarks/random_primary/metrics_per_holdout.csv")
    p.add_argument("--prepared-2006",type=Path,default=s1.CROSS/"real_2006_01_omni_qualified_inputs")
    p.add_argument("--reference-2006",type=Path,default=s1.CROSS/"real_2006_01_benchmark/metrics_per_holdout.csv")
    for year in (2005,2006):
        name=f"omni_{year}0101_5min"+("_gap_preserving" if year==2006 else "")+".npy"
        p.add_argument(f"--omni-{year}",type=Path,default=s1.DATA/f"omni_real_data/omni_5min/{year}"/name)
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    report={"stage":"D3/D4 fixed-weight sampler screening","status":"running",
            "utc":datetime.now(timezone.utc).isoformat(),"rows":[],"errors":[],
            "plan":{str(k):list(v) for k,v in CASE_PLAN.items()},
            "widths_h":list(WIDTHS),"arms":[{"arm":n,"t_T":t,"initialization":i,"r":r,"j":10} for n,t,i,r in ARMS],
            "limitations":["Purposive existing diagnostic cases, not independent test set.",
                "One historical seed per sector; follow-up multi-seed confirmation needed.",
                "Different T/r change both time range and network calls; runtime is recorded.",
                "A1/A4 use identical forward epsilon at T=299 but unit variance; not a training-marginal guarantee.",
                "T=999 near terminal forward-zero noise is almost unit noise; no redundant unit-noise T=999 arm.",
                "Terminal t=0 probe does not correct earlier t=1 known-region transition.",
                "Upper-unclipped output is diagnostic extrapolation, not a validated production method.",
                "Only conditional model screened; no claim of a fair architecture ablation."]}
    try:
        report["git_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=s1.ROOT,text=True).strip()
        report["script_sha256"]=s1.sha(Path(__file__))
        stage1=json.loads(args.stage1.read_text(encoding="utf-8"))
        report["stage1_sha256"]=s1.sha(args.stage1)
        require(stage1["static_gate_pass"] and not stage1["blockers"] and
                stage1["reproduction"]["status"]=="pass" and len(stage1["reproduction"]["rows"])==6 and
                all(r["within_screening_tolerance"] for r in stage1["reproduction"]["rows"]),
                "Stage1 static and six-run reproduction gate required")
        report["checkpoint_sha256"]=s1.sha(args.cond_checkpoint)
        require(report["checkpoint_sha256"]==s1.EXPECTED_CKPT["conditional"]==
                stage1["checkpoints"]["conditional"]["sha256"],"Conditional checkpoint identity mismatch")
        report["normalizer_sha256"]=s1.sha(args.cond_norm)
        require(report["normalizer_sha256"]==EXPECTED_NORMALIZER==
                stage1["normalizers"]["conditional"]["identity"]["sha256"],"Conditional normalizer identity mismatch")
        norm,_=s1.load_norm(args.cond_norm)
        old=load_legacy()
        import torch
        report["torch_version"]=str(torch.__version__)
        device=old.choose_device(args.device)
        report["device"]=str(device)
        data=load_plan(args,stage1,old,norm)
        model=old.build_conditional_model(args.cond_checkpoint,device)
        # Run all baseline cases first. Any mismatch blocks variants.
        for arm in ARMS:
            for d in data:
                print(f"{arm[0]} | {d['case']} | {d['width']:g}h",flush=True)
                row=run_one(d,arm,model,norm,old,device,torch)
                report["rows"].append(row)
                report["summary"]=summarize(report["rows"])
                write_report(args.output,report)
                print(f"  RMSE={row['output']['clipped']['rmse']:.6f}; "
                      f"raw>1={row['output']['target_above_1_n']}; "
                      f"calls={row['schedule']['actual_unet_calls']}; seconds={row['runtime_s']:.2f}",flush=True)
                if arm[0]=="A0_legacy":
                    require(row["baseline_reproduction_pass"],"Legacy replica failed historical RMSE gate: "+d["case"])
        require(len(report["rows"])==len(ARMS)*len(data),"Incomplete planned run")
        report["status"]="complete"
    except Exception as exc:
        report["status"]="blocked"
        report["errors"].append(type(exc).__name__+": "+str(exc))
    finally:
        report["summary"]=summarize(report["rows"])
        write_report(args.output,report)
    print(json.dumps({"status":report["status"],"n_runs":len(report["rows"]),
                      "errors":report["errors"],"output":str(args.output)},ensure_ascii=False,indent=2))
    if report["status"]!="complete":
        raise SystemExit(2)

if __name__=="__main__":
    main()
