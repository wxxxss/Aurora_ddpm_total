#!/usr/bin/env python3
# D7、D8 模拟域与观测域差异
# 方法　重新比较 72 个历史扇区，在匹配支持上分析残差插值和模拟目标替换结果。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　paper_modif/Second_revision/Model_Diagnostic/stage4_domain_diagnostic.py

"""D7/D8: historical 72-sector comparison, signed residual interpolation,
matched-support domain audit, and eight fixed-weight synthetic-target probes.
Only stage4_summary.json is written. No training or changes to original code.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'paper_modif/Second_revision/Model_Diagnostic/stage4_domain_diagnostic.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import stage1_preflight as s1
import stage2_sampler_diagnostic as s2

HERE=Path(__file__).resolve().parent
STAGE3_SHA="88f5340f40d7f75e48980e922893dab8b8a3b06b94087b8e3840edefc1c76f7e"
STAGE1_SHA="76035d58b42e6a97d6439651518b83bad423af8a116bdda0b40a1cfc2055304d"
METHODS=("conditional_ddpm","unconditional_ddpm","ovation_prime","interpolation","ovation_residual_interp")
require=s1.require

def interp_signed(values,known,target):
    """Legacy periodic grid-index geometry; interpolate SIGNED residuals."""
    from scipy.interpolate import griddata
    rr,cc=np.indices(values.shape)
    require(not (known & target).any() and known.any() and target.any(),"Invalid interpolation masks")
    r,c=rr[known],cc[known]
    v=np.asarray(values[known],dtype=float)
    require(np.isfinite(v).all(),"Nonfinite known residual")
    w=values.shape[1]
    pts=np.column_stack([np.tile(r,3),np.concatenate([c-w,c,c+w])])
    vals=np.tile(v,3)
    query=np.column_stack([rr[target],cc[target]])
    z=griddata(pts,vals,query,method="linear",fill_value=np.nan)
    bad=~np.isfinite(z)
    if bad.any():
        z[bad]=griddata(pts,vals,query[bad],method="nearest")
    require(np.isfinite(z).all(),"Residual interpolation failed")
    return z

def residual_baseline(flux,ova,known,target):
    r=np.zeros_like(ova,dtype=np.float64)
    r[known]=flux[known].astype(float)-ova[known].astype(float)
    pred=np.asarray(ova,dtype=float).copy()
    pred[target]=np.maximum(0.,ova[target]+interp_signed(r,known,target))
    pred[known]=flux[known]
    return pred

def distances(known,target):
    from scipy.spatial import cKDTree
    rr,cc=np.indices(known.shape)
    r,c=rr[known],cc[known];w=known.shape[1]
    pts=np.column_stack([np.tile(r,3),np.concatenate([c-w,c,c+w])])
    dist,_=cKDTree(pts).query(np.column_stack([rr[target],cc[target]]))
    return {"mean":float(dist.mean()),"p90":float(np.quantile(dist,.9)),"max":float(dist.max())}

def signature(a,mask):
    v=np.asarray(a[mask],dtype=float)
    g=s2.edge_diffs(np.asarray(a,dtype=float),mask)
    require(v.size and np.isfinite(v).all() and (v>=0).all(),"Invalid domain support")
    return {"flux":s1.describe(v),"zero_fraction":float(np.mean(v==0)),
            "fraction_ge_1":float(np.mean(v>=1)),
            "fraction_above_cap":float(np.mean(v>8.940529639942783)),
            "n_edges":int(len(g)),"abs_grid_edge_difference":s1.describe(np.abs(g))}

def normalized_error(m,truth,mask):
    rms=float(np.sqrt(np.mean(np.asarray(truth[mask],dtype=float)**2)))
    return {"truth_rms":rms,"rmse_over_truth_rms":s2.safe_ratio(m["rmse"],rms)}

def check_rmse(actual,expected,label):
    require(abs(actual-expected)<=max(1e-5,1e-5*abs(expected)),
            f"{label} RMSE does not reproduce: {actual} vs {expected}")

def aggregate(rows):
    out={}
    for y in (2005,2006):
        out[str(y)]={}
        for w in (1.,2.,4.,None):
            g=[r for r in rows if r["year"]==y and (w is None or r["width_h"]==w)]
            if not g:
                continue
            by={}
            for r in g:
                by.setdefault(r["case"],[]).append(r)
            # Keep acquisition as resampling unit; widths remain nested.
            base="conditional_ddpm"
            a={k:np.array([np.mean([r["rmse"][k] for r in group])
                          for group in by.values()]) for k in METHODS}
            idx=np.random.default_rng(20261207).integers(0,len(by),size=(5000,len(by)))
            comparisons={}
            for k in METHODS:
                if k==base:continue
                delta=a[base]-a[k]
                ci=np.quantile(delta[idx].mean(axis=1),[.025,.975])
                comparisons[k]={"ddpm_minus_method_mean":float(delta.mean()),
                    "descriptive_cluster_bootstrap_ci95":ci.tolist(),
                    "ddpm_better_acquisitions":int(np.sum(delta< -1e-6)),
                    "ddpm_better_sectors":sum(r["rmse"][base]<r["rmse"][k]-1e-6 for r in g)}
            out[str(y)]["all" if w is None else str(int(w))]={
                "n_acquisitions":len(by),"n_sectors":len(g),
                "event_equal_rmse":{k:float(v.mean()) for k,v in a.items()},
                "mean_sector_distance_grid_index":float(np.mean([r["distance"]["mean"] for r in g])),
                "comparisons":comparisons}
    return out

def self_test():
    rr,cc=np.indices((80,96))
    ova=np.full((80,96),5.,dtype=np.float32)
    flux=ova-2.
    known=(cc<24)|(cc>72)
    target=(cc>=24)&(cc<=72)&(rr>=20)&(rr<40)
    pred=residual_baseline(flux,ova,known,target)
    assert np.allclose(pred[target],3.)
    changed=flux.copy();changed[target]=987654.
    assert np.array_equal(residual_baseline(changed,ova,known,target)[target],pred[target])
    assert distances(known,target)["mean"]>0
    assert signature(flux,target)["flux"]["mean"]==3.
    print("Stage 4 signed residual / leakage / distance synthetic checks passed.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--device",default="auto")
    p.add_argument("--stage1",type=Path,default=HERE/"results/stage1_summary.json")
    p.add_argument("--stage3",type=Path,default=HERE/"results/stage3_summary.json")
    p.add_argument("--output",type=Path,default=HERE/"results/stage4_summary.json")
    p.add_argument("--cond-checkpoint",type=Path,default=s1.ROOT/"ckpt/cond/aurora_diff_best.pth")
    p.add_argument("--cond-norm",type=Path,default=s1.ROOT/"ckpt/cond/norm_params.pkl")
    p.add_argument("--prepared-2005",type=Path,default=s1.BATCH/"independent_cases")
    p.add_argument("--reference-2005",type=Path,default=s1.BATCH/"benchmarks/random_primary/metrics_per_holdout.csv")
    p.add_argument("--prepared-2006",type=Path,default=s1.CROSS/"real_2006_01_omni_qualified_inputs")
    p.add_argument("--reference-2006",type=Path,default=s1.CROSS/"real_2006_01_benchmark/metrics_per_holdout.csv")
    for y in (2005,2006):
        name=f"omni_{y}0101_5min"+("_gap_preserving" if y==2006 else "")+".npy"
        p.add_argument(f"--omni-{y}",type=Path,default=s1.DATA/f"omni_real_data/omni_5min/{y}"/name)
        p.add_argument(f"--ovation-{y}",type=Path,default=s1.DATA/f"generated_aurora_data/{y}_omni_aurora"/f"aurora_img_{y}0101.npy")
    args=p.parse_args()
    if args.self_test:self_test();return
    report={"stage":"D7/D8 residual baseline and matched-support domain diagnosis",
            "utc":datetime.now(timezone.utc).isoformat(),"status":"running",
            "errors":[],"rows":[],"domain_cases":[],"synthetic_probes":[],
            "limitations":["Existing 24 acquisitions, not a fresh independent test set; bootstrap descriptive, not population inference.",
             "Historical DDPM RMSE is reused; new interpolation and direct OVATION are checked against archived RMSE.",
             "Signed residual linear interpolation with nearest fallback in original periodic index geometry; no hyperparameter fitting.",
             "Distance is a grid-index proxy, not physical distance; lat and MLT index steps differ.",
             "Domain signatures compare interval-mean OVATION and SSUSI on identical measured support; instrument/time aggregation can also contribute.",
             "No exact historical training cube audit: time-matched OVATION is a proxy for model domain.",
             "Eight purposively selected synthetic-target probes reuse existing geometry, matched solar and seed; different target magnitude/structure means absolute RMSE alone is not a fair comparison.",
             "Only grid-edge roughness is evaluated; no PSD or raw Polar QC claimed. No claim of causal proof of domain gap."]}
    try:
        report["git_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=s1.ROOT,text=True).strip()
        report["script_sha256"]=s1.sha(Path(__file__))
        report["stage1_sha256"]=s1.sha(args.stage1);report["stage3_sha256"]=s1.sha(args.stage3)
        require(report["stage1_sha256"]==STAGE1_SHA and report["stage3_sha256"]==STAGE3_SHA,"Use original reviewed stage1/3 reports")
        a=json.loads(args.stage1.read_text());b=json.loads(args.stage3.read_text())
        require(a["static_gate_pass"] and not a["blockers"] and a["reproduction"]["status"]=="pass","Stage1 gate failed")
        require(b["status"]=="complete" and not b["errors"] and len(b["rows"])==52 and
                b["stage1_sha256"]==report["stage1_sha256"],"Stage3 gate failed")
        b0={(r["case"],r["width_h"]):r for r in b["rows"] if r["arm"]=="B0_matched_T300"}
        require(len(b0)==8 and all(r["stage2_reproduction_pass"] for r in b0.values()),"Missing B0 reference")
        report["checkpoint_sha256"]=s1.sha(args.cond_checkpoint);report["normalizer_sha256"]=s1.sha(args.cond_norm)
        require(report["checkpoint_sha256"]==b["checkpoint_sha256"]==s1.EXPECTED_CKPT["conditional"] and
                report["normalizer_sha256"]==b["normalizer_sha256"]==s2.EXPECTED_NORMALIZER,"Model identity changed")
        norm,_=s1.load_norm(args.cond_norm)
        old=s2.load_legacy()
        import torch
        device=old.choose_device(args.device);report["device"]=str(device)
        probes=[]
        for y in (2005,2006):
            c=a["cohorts"][str(y)]
            prep=getattr(args,f"prepared_{y}");refpath=getattr(args,f"reference_{y}")
            op=getattr(args,f"omni_{y}");vp=getattr(args,f"ovation_{y}")
            require(s1.sha(prep/"manifest.json")==c["manifest"]["sha256"] and
                    s1.sha(refpath)==c["reference_csv"]["sha256"] and s1.sha(op)==c["omni"]["sha256"],"Cohort identity changed")
            manifest=json.loads((prep/"manifest.json").read_text())
            ids=[str(x["case_id"]) for x in manifest["cases"]]
            refs,groups=s1.read_refs(refpath,ids)
            require(len(ids)==12,"Expected original 12 acquisitions")
            cube=np.load(vp,mmap_mode="r",allow_pickle=False)
            require(vp.name==c["ovation"]["file"] and vp.stat().st_size==c["ovation"]["bytes"] and
                    list(cube.shape)==c["ovation"]["shape"],"OVATION cube metadata changed")
            omni=np.load(op,allow_pickle=True)
            for i,case in enumerate(ids):
                audit=next(x for x in c["cases"] if x["case"]==case)
                require(s1.sha(prep/case/(case+"_swath_case.npz"))==audit["npz_sha256"] and
                        s1.sha(prep/case/(case+"_metadata.json"))==audit["metadata_sha256"],"Prepared data changed")
                arrays,meta=old.load_case(prep,case)
                flux=np.asarray(arrays["flux_grid"],dtype=np.float32)
                obs=np.asarray(arrays["obs_mask"],dtype=bool)
                start=old.as_datetime(meta["acquisition_start"]);end=old.as_datetime(meta["acquisition_end"])
                ova,i0,i1=old.ovation_interval_mean(cube,old.ovation_start_from_path(vp),start,end)
                require([i0,i1]==audit["ovation_frames"] and np.isfinite(ova).all() and (ova>=0).all(),"Invalid OVATION interval/flux")
                solar=old.normalize_solar(old.interval_mean_solar(omni,start,end),norm)
                report["domain_cases"].append({"year":y,"case":case,"support_n":int(obs.sum()),
                    "ovation_map_sha256":s1.hashlib.sha256(ova.tobytes()).hexdigest(),
                    "ssusi":signature(flux,obs),"ovation":signature(ova,obs),
                    "ovation_vs_ssusi":s2.metrics(flux,ova,obs)})
                for w in s1.WIDTHS:
                    ref=refs[(case,w,1)]
                    target,known=s1.select_fixed(flux,obs,w,ref)
                    h=next(h for h in audit["holdouts"] if h["width_h"]==w)
                    require(s1.mask_sha(target)==h["target_sha256"],"Mask SHA changed")
                    r={k:float(v) for k,v in h["reference_rmse"].items() if k in METHODS}
                    interp=old.interpolation_baseline(flux,known,target)
                    check_rmse(float(old.compute_metrics(flux,interp,target)["rmse"]),r["interpolation"],case+" interpolation")
                    check_rmse(float(old.compute_metrics(flux,ova,target)["rmse"]),r["ovation_prime"],case+" OVATION")
                    residual=residual_baseline(flux,ova,known,target)
                    m=s2.metrics(flux,residual,target)
                    r["ovation_residual_interp"]=m["rmse"]
                    report["rows"].append({"year":y,"case":case,"width_h":w,
                        "target_sha256":h["target_sha256"],"target_n":int(target.sum()),
                        "known_n":int(known.sum()),"rmse":r,"distance":distances(known,target),
                        "residual_metrics":m,"ssusi_target":signature(flux,target),
                        "ovation_target":signature(ova,target)})
                    if (case,w) in b0:
                        prev=b0[(case,w)]
                        seed=s1.SEED+i*1000+s1.WIDTHS.index(w)*100+10
                        require(prev["seed"]==seed and prev["target_sha256"]==h["target_sha256"] and
                                np.array_equal(np.asarray(prev["solar_normalized"],dtype=np.float32),solar),"Synthetic probe pairing mismatch")
                        probes.append((case,y,w,seed,ova.copy(),flux,known,target,solar,prev))
                print(f"D7/D8 {case}: 3 sectors verified",flush=True)
                s2.write_report(args.output,report)
        require(len(report["rows"])==72 and len(report["domain_cases"])==24 and len(probes)==8,"Incomplete fixed cohort")
        report["summary"]=aggregate(report["rows"])
        s2.write_report(args.output,report)
        model=old.build_conditional_model(args.cond_checkpoint,device)
        for case,y,w,seed,ova,flux,known,target,solar,prev in probes:
            # Same known and target geometry as real task, but substitute OVATION
            # consistently as BOTH known input and hidden reference; no extra support.
            pred=old.run_conditional(model,device,ova,known,solar,norm,seed=seed)
            require(np.array_equal(pred[known],ova[known]),"Synthetic known pixels changed")
            m=s2.metrics(ova,pred,target)
            im=s2.metrics(ova,old.interpolation_baseline(ova,known,target),target)
            rm=prev["output"]["clipped"]
            report["synthetic_probes"].append({"case":case,"year":y,"width_h":w,"seed":seed,
                "target_sha256":prev["target_sha256"],
                "synthetic_ddpm":m,"synthetic_interpolation":im,"real_ddpm":rm,
                "synthetic_relative":normalized_error(m,ova,target),
                "synthetic_interpolation_relative":normalized_error(im,ova,target),
                "real_relative":normalized_error(rm,flux,target)})
            print(f"OVATION probe {case} {w:g}h RMSE={m['rmse']:.6f}",flush=True)
            s2.write_report(args.output,report)
        require(len(report["synthetic_probes"])==8,"Incomplete synthetic probes")
        report["status"]="complete"
    except Exception as exc:
        report["status"]="blocked";report["errors"].append(type(exc).__name__+": "+str(exc))
    finally:
        s2.write_report(args.output,report)
    print(json.dumps({"status":report["status"],"n_sectors":len(report["rows"]),
                      "n_domain_cases":len(report["domain_cases"]),"n_probes":len(report["synthetic_probes"]),
                      "errors":report["errors"],"output":str(args.output)},ensure_ascii=False,indent=2))
    if report["status"]!="complete":raise SystemExit(2)

if __name__=="__main__":
    main()
