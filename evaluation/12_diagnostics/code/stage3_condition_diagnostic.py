#!/usr/bin/env python3
# D5、D6 观测与太阳风条件
# 方法　复用八个扇区，成对改变观测输入和太阳风条件，比较固定模型的重建表现。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　paper_modif/Second_revision/Model_Diagnostic/stage3_condition_diagnostic.py

"""Stage 3 D5/D6: paired observation/solar ablation of the existing conditional model.
Uses stage1/2 local reports and exactly their eight diagnostic sectors.
One output JSON, atomically updated. No training, plots, or saved arrays.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'paper_modif/Second_revision/Model_Diagnostic/stage3_condition_diagnostic.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import stage1_preflight as s1
import stage2_sampler_diagnostic as s2

HERE=Path(__file__).resolve().parent
EXPECTED_STAGE2="28511390c375edd2eb59504d6d1a895d1d1a4a7641def13f792e7fd1904883ae"
ARMS=("B0_matched_T300","B1_no_obs_T300","B2_swapped_solar","B3_cohort_mean_solar",
      "B4_matched_T1000","B5_no_obs_T1000","B6_unclipped_known_input","B7_hidden_truth_perturb")
PAIR_BASE={"B1_no_obs_T300":"B0_matched_T300","B2_swapped_solar":"B0_matched_T300",
           "B3_cohort_mean_solar":"B0_matched_T300","B5_no_obs_T1000":"B4_matched_T1000",
           "B6_unclipped_known_input":"B0_matched_T300","B7_hidden_truth_perturb":"B0_matched_T300"}

def require(ok,msg):
    s1.require(ok,msg)

def key(d):
    return (d["case"],float(d["width"]))

def report_key(r):
    return (r["case"],float(r["width_h"]))

def get_solar(data,stage1,norm,old):
    cases={}
    for d in data:
        v=np.asarray(d["solar"],dtype=np.float32).reshape(5)
        require(np.isfinite(v).all(),"Invalid normalized solar vector")
        if d["case"] in cases:
            require(np.array_equal(cases[d["case"]],v),"Solar differs across widths")
        cases[d["case"]]=v
    # Swap full vectors between the two diagnostic acquisitions within each year.
    donors={}
    for ids in s2.CASE_PLAN.values():
        require(len(ids)==2,"Expected two cases per year")
        donors[ids[0]]=ids[1];donors[ids[1]]=ids[0]
    # Mean of 24 archived case-wise raw vectors, then original normalization.
    # This is a diagnostic-cohort reference, NOT the unknown training mean.
    raw=np.array([[c["solar"]["mean_raw"][k] for k in s1.FIELDS]
                  for y in ("2005","2006") for c in stage1["cohorts"][y]["cases"]],dtype=np.float64)
    require(raw.shape==(24,5) and np.isfinite(raw).all(),"Expected 24 finite solar vectors")
    avg_raw=raw.mean(axis=0).astype(np.float32)
    avg=np.asarray(old.normalize_solar(avg_raw,norm),dtype=np.float32).reshape(5)
    require(np.isfinite(avg).all(),"Invalid cohort mean")
    return cases,donors,avg,avg_raw

def prepare_input(flux,known,norm,old,unclip=False):
    supplied=np.where(known,flux,0.).astype(np.float32)
    if not unclip:
        return old.normalize_aurora(supplied,norm).astype(np.float32)
    a=norm["aurora"]
    # Change ONLY upper input clipping on known pixels. Original scaler unchanged.
    z=(np.log1p(supplied)-float(a["min"]))/float(a["range"])
    return np.maximum(z,0.).astype(np.float32)

def prediction_response(current,baseline,target,norm):
    a=np.asarray(current[target],dtype=float)
    b=np.asarray(baseline[target],dtype=float)
    require(np.isfinite(a).all() and np.isfinite(b).all(),"Nonfinite response")
    lo,span=float(norm["aurora"]["min"]),float(norm["aurora"]["range"])
    pa=np.maximum(np.expm1(np.clip(a,0.,1.)*span+lo),0.)
    pb=np.maximum(np.expm1(np.clip(b,0.,1.)*span+lo),0.)
    return {"raw_normalized_rms_change":float(np.sqrt(np.mean((a-b)**2))),
            "raw_normalized_max_abs_change":float(np.max(np.abs(a-b))),
            "physical_rms_change":float(np.sqrt(np.mean((pa-pb)**2)))}

def run_one(d,arm,cases,donors,avg,model,norm,old,device,torch):
    flux,known,target=d["flux"],d["known"],d["target"]
    noobs=arm in ("B1_no_obs_T300","B5_no_obs_T1000")
    t_T=1000 if arm in ("B4_matched_T1000","B5_no_obs_T1000") else 300
    supplied_mask=np.zeros_like(known) if noobs else known
    input_flux=flux
    if arm=="B7_hidden_truth_perturb":
        input_flux=flux.copy()
        input_flux[target]=987654.
    x=prepare_input(input_flux,supplied_mask,norm,old,arm=="B6_unclipped_known_input")
    require(np.isfinite(x).all(),"Nonfinite normalized input")
    if arm=="B7_hidden_truth_perturb":
        require(np.array_equal(x,prepare_input(flux,known,norm,old)),"Hidden truth changed supplied input")
    if arm=="B2_swapped_solar":
        source=donors[d["case"]];solar=cases[source]
    elif arm=="B3_cohort_mean_solar":
        source="24_case_cohort_raw_mean";solar=avg
    else:
        source=d["case"];solar=cases[source]
    image=torch.from_numpy(x[None,None]).to(device=device,dtype=torch.float32)
    mask=torch.from_numpy(supplied_mask.astype(np.float32)[None,None]).to(device)
    cond=torch.from_numpy(solar[None]).to(device=device,dtype=torch.float32)
    old.set_seed(d["seed"],device)
    s2.sync(device,torch)
    t=time.perf_counter()
    with torch.no_grad():
        raw,_,schedule=s2.sample_probe(model,image,mask,cond,t_T,"forward_zero",10,torch)
        s2.sync(device,torch)
    elapsed=time.perf_counter()-t
    raw=raw.detach().cpu().numpy()[0,0]
    # Evaluation always on the same hidden truth, never on copied pixels.
    # For noobs this is equivalent on target to generating then copying known observations.
    out=s2.analyze_raw(raw,flux,known,target,norm,old)
    actual_known_error=float(np.max(np.abs(raw[supplied_mask]-x[supplied_mask]))) if supplied_mask.any() else None
    require(actual_known_error is None or actual_known_error==0.,"Normalized observed pixels not retained")
    return {"arm":arm,"year":d["year"],"case":d["case"],"width_h":d["width"],
            "seed":d["seed"],"target_sha256":d["target_sha256"],"target_n":int(target.sum()),
            "known_n":int(known.sum()),"input_known_n":int(supplied_mask.sum()),
            "known_above_cap_n":d["known_above_cap_n"],
            "input_above_1_n":int(np.count_nonzero(x[supplied_mask]>1.)),
            "input_max":float(x[supplied_mask].max()) if supplied_mask.any() else None,
            "solar_source":source,"solar_normalized":solar.tolist(),
            "solar_l2_change":float(np.linalg.norm(solar-cases[d["case"]])),
            "reference_methods":d["reference_methods"],"runtime_s":elapsed,"schedule":schedule,
            "normalized_known_max_abs_error":actual_known_error,"output":out},raw

def summarize(rows):
    result={}
    ref={(r["arm"],*report_key(r)):r for r in rows}
    for arm in ARMS:
        g=[r for r in rows if r["arm"]==arm]
        if not g:
            continue
        m=[r["output"]["clipped"] for r in g]
        item={"n_sectors":len(g),"n_acquisitions":len({r["case"] for r in g}),
              "mean_rmse":float(np.mean([x["rmse"] for x in m])),
              "mean_mae":float(np.mean([x["mae"] for x in m])),
              "mean_bias":float(np.mean([x["bias"] for x in m])),
              "mean_runtime_s":float(np.mean([r["runtime_s"] for r in g]))}
        for field in ("peak_ratio","p95_ratio","p99_ratio","mean_abs_grid_gradient_ratio",
                      "area_weighted_flux_ratio","rmse_truth_ge_1","rmse_truth_lt_point1"):
            vals=[x[field] for x in m if x[field] is not None]
            item["mean_"+field]=float(np.mean(vals)) if vals else None
            item["n_"+field]=len(vals)
        if arm in PAIR_BASE:
            pairs=[(r,ref[(PAIR_BASE[arm],*report_key(r))]) for r in g if (PAIR_BASE[arm],*report_key(r)) in ref]
            changes=[r["output"]["clipped"]["rmse"]-b["output"]["clipped"]["rmse"] for r,b in pairs]
            by_case={}
            for (r,b),delta in zip(pairs,changes):
                by_case.setdefault(r["case"],[]).append(delta)
            item.update({"paired_base":PAIR_BASE[arm],"n_pairs":len(pairs),
                         "mean_paired_rmse_delta":float(np.mean(changes)) if changes else None,
                         "acquisition_equal_mean_delta":float(np.mean([np.mean(v) for v in by_case.values()])) if by_case else None,
                         "per_acquisition_rmse_delta":{k:float(np.mean(v)) for k,v in by_case.items()},
                         "base_better_n":sum(x>1e-6 for x in changes),
                         "variant_better_n":sum(x< -1e-6 for x in changes),
                         "near_tie_n":sum(abs(x)<=1e-6 for x in changes)})
            for field in ("raw_normalized_rms_change","physical_rms_change","raw_normalized_max_abs_change"):
                v=[r["response_vs_base"][field] for r,b in pairs if "response_vs_base" in r]
                item["mean_"+field]=float(np.mean(v)) if v else None
        result[arm]=item
    return result

def self_test():
    class Old:
        @staticmethod
        def normalize_aurora(x,n):
            a=n["aurora"]
            return np.clip((np.log1p(x)-a["min"])/a["range"],0.,1.)
    norm={"aurora":{"min":0.,"range":np.log1p(10.)}}
    f=np.array([[20.,3.],[0.,50.]],dtype=np.float32)
    k=np.array([[True,True],[True,False]])
    a=prepare_input(f,k,norm,Old)
    b=prepare_input(f,k,norm,Old,True)
    assert a[0,0]==1. and b[0,0]>1. and a[1,1]==b[1,1]==0.
    f[1,1]=987654.
    assert np.array_equal(a,prepare_input(f,k,norm,Old))
    q=prediction_response(a,a,~k,norm)
    assert q["physical_rms_change"]==0.
    print("Stage 3 synthetic input and response checks passed.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--device",default="auto")
    p.add_argument("--stage1",type=Path,default=HERE/"results/stage1_summary.json")
    p.add_argument("--stage2",type=Path,default=HERE/"results/stage2_summary.json")
    p.add_argument("--output",type=Path,default=HERE/"results/stage3_summary.json")
    p.add_argument("--cond-checkpoint",type=Path,default=s1.ROOT/"ckpt/cond/aurora_diff_best.pth")
    p.add_argument("--cond-norm",type=Path,default=s1.ROOT/"ckpt/cond/norm_params.pkl")
    p.add_argument("--prepared-2005",type=Path,default=s1.BATCH/"independent_cases")
    p.add_argument("--reference-2005",type=Path,default=s1.BATCH/"benchmarks/random_primary/metrics_per_holdout.csv")
    p.add_argument("--prepared-2006",type=Path,default=s1.CROSS/"real_2006_01_omni_qualified_inputs")
    p.add_argument("--reference-2006",type=Path,default=s1.CROSS/"real_2006_01_benchmark/metrics_per_holdout.csv")
    for y in (2005,2006):
        name=f"omni_{y}0101_5min"+("_gap_preserving" if y==2006 else "")+".npy"
        p.add_argument(f"--omni-{y}",type=Path,default=s1.DATA/f"omni_real_data/omni_5min/{y}"/name)
    args=p.parse_args()
    if args.self_test:
        self_test();return
    report={"stage":"D5/D6 paired observation and solar ablation + input cap/leakage probes",
            "utc":datetime.now(timezone.utc).isoformat(),"status":"running","rows":[],"errors":[],
            "limitations":["Same four purposively selected acquisitions and eight original sectors; not independent generalization.",
                "Fixed existing seed per sector; no statistical independence of pixels or widths.",
                "No-observation T300 is zero-image initialized, not a standard terminal-prior generator; matched T1000 pair checks this limitation.",
                "No-observation comparisons remove observation initialization and every injection together, not the marginal contribution of each step.",
                "Within-year solar swap uses whole valid case vectors; sensitivity is not physical causality.",
                "Cohort mean uses 24 evaluation cases, not historical training mean; exploratory baseline only.",
                "Unclipped known inputs extrapolate beyond training scaling; diagnostic only.",
                "B7 checks one prediction-level hidden truth perturbation, not all possible leakage paths."]}
    try:
        report["git_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=s1.ROOT,text=True).strip()
        report["script_sha256"]=s1.sha(Path(__file__))
        report["stage1_sha256"]=s1.sha(args.stage1)
        report["stage2_sha256"]=s1.sha(args.stage2)
        require(report["stage2_sha256"]==EXPECTED_STAGE2,"Stage2 report differs from reviewed report")
        a=json.loads(args.stage1.read_text(encoding="utf-8"))
        b=json.loads(args.stage2.read_text(encoding="utf-8"))
        require(a["static_gate_pass"] and not a["blockers"] and a["reproduction"]["status"]=="pass",
                "Stage1 gate not passed")
        require(b["status"]=="complete" and not b["errors"] and len(b["rows"])==48 and
                report["stage1_sha256"]==b["stage1_sha256"],"Stage2/Stage1 identity gate failed")
        report["checkpoint_sha256"]=s1.sha(args.cond_checkpoint)
        report["normalizer_sha256"]=s1.sha(args.cond_norm)
        require(report["checkpoint_sha256"]==b["checkpoint_sha256"]==s1.EXPECTED_CKPT["conditional"] and
                report["normalizer_sha256"]==b["normalizer_sha256"]==s2.EXPECTED_NORMALIZER,
                "Checkpoint or normalizer identity changed")
        norm,_=s1.load_norm(args.cond_norm)
        old=s2.load_legacy()
        import torch
        report["torch_version"]=str(torch.__version__)
        device=old.choose_device(args.device);report["device"]=str(device)
        data=s2.load_plan(args,a,old,norm)
        cases,donors,avg,avg_raw=get_solar(data,a,norm,old)
        report["solar_donors"]=donors
        report["cohort_mean_raw"]=dict(zip(s1.FIELDS,map(float,avg_raw)))
        report["cohort_mean_normalized"]=avg.tolist()
        prev={(r["arm"],*report_key(r)):r for r in b["rows"]}
        for d in data:
            r=prev[("A0_legacy",*key(d))]
            require(r["baseline_reproduction_pass"] and r["seed"]==d["seed"] and
                    r["target_sha256"]==d["target_sha256"],"Stage2 baseline identity mismatch")
        cap_keys=[key(d) for d in data if d["known_above_cap_n"]>0]
        # Largest number of clipped known input pixels, deterministic ties by case/width.
        leak_key=key(max(data,key=lambda d:(d["known_above_cap_n"],d["case"],d["width"])))
        report["plan"]={"main_runs":6*len(data),"input_cap_runs":len(cap_keys),
                        "leakage_runs":1,"total":6*len(data)+len(cap_keys)+1,
                        "cap_keys":cap_keys,"leak_key":leak_key}
        model=old.build_conditional_model(args.cond_checkpoint,device)
        raw_cache={}
        for arm in ARMS:
            for d in data:
                k=key(d)
                if arm=="B6_unclipped_known_input" and k not in cap_keys:
                    continue
                if arm=="B7_hidden_truth_perturb" and k!=leak_key:
                    continue
                print(f"{arm} | {d['case']} | {d['width']:g}h",flush=True)
                row,raw=run_one(d,arm,cases,donors,avg,model,norm,old,device,torch)
                if arm in ("B0_matched_T300","B4_matched_T1000"):
                    oldarm="A0_legacy" if arm=="B0_matched_T300" else "A2_T1000_forward_zero"
                    target_rmse=prev[(oldarm,*k)]["output"]["clipped"]["legacy_rmse"]
                    delta=abs(row["output"]["clipped"]["legacy_rmse"]-target_rmse)
                    row["stage2_reference_rmse"]=target_rmse
                    row["stage2_abs_difference"]=delta
                    row["stage2_reproduction_pass"]=delta<=max(1e-4,1e-3*abs(target_rmse))
                    raw_cache[(arm,*k)]=raw.copy()
                if arm in PAIR_BASE:
                    row["response_vs_base"]=prediction_response(raw,raw_cache[(PAIR_BASE[arm],*k)],d["target"],norm)
                if arm=="B7_hidden_truth_perturb":
                    row["prediction_invariance_pass"]=row["response_vs_base"]["raw_normalized_max_abs_change"]<=1e-6
                report["rows"].append(row)
                report["summary"]=summarize(report["rows"])
                s2.write_report(args.output,report)
                print(f"  RMSE={row['output']['clipped']['rmse']:.6f} seconds={row['runtime_s']:.2f}",flush=True)
                require(row.get("stage2_reproduction_pass",True),"Stage2 reproduction mismatch")
                require(row.get("prediction_invariance_pass",True),"Prediction-level hidden truth invariance failed")
        require(len(report["rows"])==report["plan"]["total"],"Incomplete planned runs")
        report["status"]="complete"
    except Exception as exc:
        report["status"]="blocked";report["errors"].append(type(exc).__name__+": "+str(exc))
    finally:
        report["summary"]=summarize(report["rows"])
        s2.write_report(args.output,report)
    print(json.dumps({"status":report["status"],"n_runs":len(report["rows"]),
                      "errors":report["errors"],"output":str(args.output)},ensure_ascii=False,indent=2))
    if report["status"]!="complete":
        raise SystemExit(2)

if __name__=="__main__":
    main()
