#!/usr/bin/env python3
# 扩展开发集的先验基线
# 方法　按事件匹配 OVATION 先验并比较直接与残差插值，保留相同验证支持。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage6b_prepare_prior.py

"""6b.1: complete expanded event priors and matched development baselines.
Reuse authenticated 2006/07 priors. Generate 2010-15 only. No training.
Never touch reserved years or modify existing corpus, priors, or weights.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage6b_prepare_prior.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import stage5b_prepare as p
import stage5b_full as qc
import stage5b_repair_prior as repair
import stage6a_direct as b
import stage6a_train_expanded as exp

RESULT_SHA="e1b81ac20a1a87836f07139a86d41b2f01372790193ec61dc2c31d6ab2b73bb4"
BEST_SHA="021a504c30c14561ab7066104774ea6405f0d9085436bb2b1f60d3a76e241c52"
OLD_PRIOR_MANIFEST="53c5cbe019e9b789c7dc5ea59dfa59b292fea75cc42b23894f2a15bd4df4e557"
EXPECTED={"2006":3112,"2007":3344,"2010":2718,"2011":2523,"2012":2616,"2013":2483,"2014":2359,"2015":2398}

def read_prior(root,r,entry):
    rel=Path(entry["npz"])
    p.require(entry["status"]=="generated" and entry["source_npz_sha256"]==r["npz_sha256"] and
              entry["case"]==r["case"] and entry["role"]==r["role"] and entry["month"]==r["month"],"Prior identity differs")
    p.require(not rel.is_absolute() and len(rel.parts)==3 and rel.parts[:2]==(r["role"],r["month"]) and
              rel.name==r["case"]+"_prior.npz" and (root/rel).resolve().is_relative_to(root.resolve()),"Bad prior path")
    f=root/rel
    p.require(p.sha(f)==entry["sha256"],"Prior SHA differs")
    with np.load(f,allow_pickle=False) as z:
        g=z["prior"].astype(np.float32)
        p.require(g.shape==(80,96) and np.isfinite(g).all() and (g>=0).all() and
                  np.array_equal(z["mlat"],p.LAT) and np.array_equal(z["mlt"],p.MLT),"Prior grid invalid")
    return g

def signed_interp(g,k,q):
    from scipy.interpolate import griddata
    from scipy.spatial import QhullError
    xy=np.argwhere(k).astype(float);v=g[k]
    a=np.concatenate([xy+[0,-96],xy,xy+[0,96]])
    target=np.argwhere(q).astype(float)
    try:z=griddata(a,np.tile(v,3),target,method="linear")
    except QhullError:z=np.full(len(target),np.nan)
    bad=~np.isfinite(z)
    if bad.any():z[bad]=griddata(a,np.tile(v,3),target[bad],method="nearest")
    return z

def residual_interp(g,s,q,prior):
    # Signed residuals are never clipped before interpolation.
    k=s&~q
    out=prior.copy()
    out[q]=np.maximum(0,prior[q]+signed_interp(g-prior,k,q))
    return out

def self_test():
    repair.self_test()
    s=np.ones((80,96),bool);q=p.holdouts(s,"6b-test")[0][2]
    prior=np.full((80,96),3.,np.float32)
    g=np.ones_like(prior)
    result=residual_interp(g,s,q,prior)
    assert np.allclose(result[q],1)
    g[q]=100000
    assert np.array_equal(result[q],residual_interp(g,s,q,prior)[q])
    print("6b.1 signed residual interpolation and hidden-target invariance PASS")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--device",default="npu:0",help="Only for frozen model inference; prior generation uses CPU")
    ap.add_argument("--data-root",type=Path,default=p.OUT/"5b_full_qc")
    ap.add_argument("--expanded-root",type=Path,default=p.OUT/"6a_expanded_corpus")
    ap.add_argument("--old-prior-root",type=Path,default=p.OUT/"5b_prior_repair_v3")
    ap.add_argument("--expanded-result",type=Path,default=p.OUT/"stage6a_expanded_train/stage6a_expanded_train_summary.json")
    ap.add_argument("--output-root",type=Path,default=p.OUT/"stage6b_prior")
    args=ap.parse_args()
    if args.self_test:self_test();return
    out=args.output_root.resolve()
    roots=[p.ROOT,args.data_root.resolve(),args.expanded_root.resolve(),args.old_prior_root.resolve(),args.expanded_result.parent.resolve()]
    p.require(all(out!=r and r not in out.parents and out not in r.parents for r in roots),"Independent output required")
    out.mkdir(parents=True,exist_ok=False)
    dest=out/"stage6b_prior_summary.json"
    report={"stage":"6b.1","status":"running","script_sha256":p.sha(Path(__file__)),
        "expanded_training_summary_sha256":RESULT_SHA,"checkpoint_sha256":BEST_SHA,
        "reserved_years_opened":False,"training_performed":False,"months":[],"probes":[],"errors":[]}
    try:
        p.require(p.sha(args.expanded_result)==RESULT_SHA and p.sha(args.expanded_result.parent/"best.pth")==BEST_SHA,"Expanded result fingerprint differs")
        result=json.loads(args.expanded_result.read_text())
        p.require(result["status"]=="expanded_training_complete" and not result["errors"] and result["reserved_years_opened"] is False,"Expanded training gate")
        p.require(p.sha(Path(b.__file__))==result["config"]["base_module_sha256"] and
                  p.sha(Path(exp.__file__))==result["config"]["script_sha256"],"Training helpers changed")
        _,old=b.load_manifest(args.data_root,report)
        new=exp.load_expanded(args.expanded_root)
        refs=[(args.data_root,r) for role in old for r in old[role] if r["solar_status"]=="raw_complete"]+[
            (args.expanded_root,r) for r in new if r["solar_status"]=="raw_complete"]
        p.require(Counter(r["month"][:4] for _,r in refs)==Counter(EXPECTED) and len({r["case"] for _,r in refs})==len(refs),"Paired cohort differs")
        report["paired_by_year"]=EXPECTED
        report["paired_train"]=sum(n for y,n in EXPECTED.items() if y not in ("2007","2015"))
        report["paired_validation"]=EXPECTED["2007"]+EXPECTED["2015"]
        old_mf=args.old_prior_root/"prior_manifest.jsonl"
        old_report=json.loads((args.old_prior_root/"prior_repair_summary.json").read_text())
        p.require(old_report["status"]=="prior_complete" and old_report["reserved_years_opened"] is False and not old_report["errors"] and
                  p.sha(old_mf)==OLD_PRIOR_MANIFEST and old_report["prior_manifest_sha256"]==OLD_PRIOR_MANIFEST and
                  old_report["coefficient_sha256"]==repair.COEFF_SHA and old_report["implementation_sha256"]==repair.OVATION_SHA,"Original prior gate")
        old_entries=[json.loads(l) for l in old_mf.read_text().splitlines() if l.strip()]
        old_index={e["case"]:e for e in old_entries}
        p.require(len(old_entries)==len(old_index)==6456 and set(old_index)=={r["case"] for root,r in refs if root==args.data_root},"Old prior identity")
        for root,r in refs:
            if root==args.data_root:
                p.require(p.sha(root/r["npz"])==r["npz_sha256"],"Old observation SHA differs")
                read_prior(args.old_prior_root,r,old_index[r["case"]])
        report["old_priors_verified"]=6456
        sys.path.insert(0,str(p.ROOT))
        from auroramaps import ovation as ao
        p.require(p.sha(qc.PREMODEL)==repair.COEFF_SHA and p.sha(Path(ao.__file__))==repair.OVATION_SHA,"OVATION implementation/coefficients changed")
        report["coefficient_sha256"]=repair.COEFF_SHA;report["implementation_sha256"]=repair.OVATION_SHA
        report["prior_policy"]=qc.PRIOR_POLICY+"_rowwise_periodic_coordinates"
        models=(ao.FluxEstimator("diff","electron energy flux"),ao.FluxEstimator("mono","electron energy flux"))
        qc.regrid=repair.regrid_rows
        expansion=json.loads((args.expanded_root/"stage6a_expand_summary.json").read_text())
        omni_hash={m["month"]:m["omni_npz_sha256"] for m in expansion["months"]}
        groups=defaultdict(list)
        for root,r in refs:
            if root==args.expanded_root:groups[(r["role"],r["month"])].append(r)
        cache={}
        def generate(r):
            key=(r["role"],r["month"])
            if key not in cache:
                f=args.expanded_root/key[0]/key[1]/"omni_raw.npz"
                p.require(p.sha(f)==omni_hash[key[1]],"Raw OMNI NPZ SHA differs")
                with np.load(f,allow_pickle=False) as z:ticks=z["utc_seconds"];x=z["values"]
                y,m=map(int,key[1].split("-"))
                p.require(np.array_equal(ticks,p.month_ticks(y,m)) and x.shape==(len(ticks),5),"OMNI grid differs")
                cache[key]=(ticks,x)
            ticks,x=cache[key];a=datetime.fromisoformat(r["start"]);z=datetime.fromisoformat(r["end"])
            v,n,status=p.match_interval(a,z,ticks,x)
            p.require(status=="raw_complete" and n==r["solar_ticks"],"Solar pairing differs")
            file=args.expanded_root/r["npz"]
            p.require(p.sha(file)==r["npz_sha256"],"Source NPZ SHA differs")
            with np.load(file,allow_pickle=False) as data:p.require(np.array_equal(data["solar"],v),"Solar vector differs")
            return qc.get_prior(models,{"start":a,"end":z,"midpoint":a+(z-a)/2},ticks,x)
        for year in ("2010","2011","2012","2013","2014","2015"):
            subset=[r for root,r in refs if root==args.expanded_root and r["month"].startswith(year)]
            for i in (0,len(subset)//2,len(subset)-1):
                r=subset[i]
                try:
                    g,detail=generate(r)
                    report["probes"].append(dict(case=r["case"],status="pass",**detail))
                except Exception as exc:report["probes"].append(dict(case=r["case"],status="fail",error=str(exc)))
        p.write_json(dest,report)
        p.require(len(report["probes"])==18 and all(r["status"]=="pass" for r in report["probes"]),"New-year prior probes failed")
        new_index={};mf=out/"prior_manifest.jsonl"
        with mf.open("w",encoding="utf-8") as stream:
            for (role,month),rows in sorted(groups.items()):
                folder=out/role/month;folder.mkdir(parents=True)
                cts=Counter();failures=[];seams=[]
                for r in rows:
                    entry={"case":r["case"],"role":role,"month":month,"source_npz_sha256":r["npz_sha256"]}
                    try:
                        g,detail=generate(r)
                        f=folder/(r["case"]+"_prior.npz");tmp=folder/(r["case"]+"_tmp.npz")
                        np.savez_compressed(tmp,prior=g,mlat=p.LAT,mlt=p.MLT)
                        with np.load(tmp,allow_pickle=False) as check:p.require(np.array_equal(check["prior"],g),"Prior roundtrip")
                        os.replace(tmp,f)
                        entry.update(status="generated",npz=str(f.relative_to(out)),sha256=p.sha(f),detail=detail)
                        new_index[r["case"]]=entry;cts["generated"]+=1
                        if detail["seam_max_abs_before_merge"] is not None:seams.append(detail["seam_max_abs_before_merge"])
                    except Exception as exc:
                        entry.update(status="failed",error=type(exc).__name__+": "+str(exc));cts["failed"]+=1
                        if len(failures)<5:failures.append(entry.copy())
                    stream.write(json.dumps(entry,allow_nan=False)+"\n")
                stream.flush()
                report["months"].append(dict(role=role,month=month,paired=len(rows),counts=dict(cts),
                    failures=failures,max_seam=max(seams) if seams else None))
                p.write_json(dest,report);print(month,dict(cts),flush=True)
        report["new_prior_manifest_sha256"]=p.sha(mf)
        report["new_prior_generated"]=len(new_index)
        p.require(len(new_index)==15097,"Incomplete new priors; do not silently alter paired training cohort")
        # Keep validation cohort fixed by time/geometry on the paired data, not flux.
        # Existing 288 all-data selection cases need not all have OMNI.
        val={y:[] for y in ("2007","2015")}
        by_case={}
        for root,r in refs:
            y=r["month"][:4]
            if y not in val:continue
            item=b.check_sample(root,r)
            val[y].append(item)
            by_case[r["case"]]=(root,r)
        sel={y:b.val_subset(sorted(items,key=lambda a:(a[0]["start"],a[0]["case"]))) for y,items in val.items()}
        report["selection_case_ids"]={y:[a[0]["case"] for a in items] for y,items in sel.items()}
        torch.set_num_threads(4)
        if args.device.startswith("npu"):
            import torch_npu
            torch.npu.set_device(args.device)
        elif args.device.startswith("cuda"):torch.cuda.set_device(args.device)
        device=torch.device(args.device)
        model=b.UNet().to(device)
        model.load_state_dict(torch.load(args.expanded_result.parent/"best.pth",map_location="cpu",weights_only=True)["model"],strict=True)
        report["paired_results"]={};report["paired_contrasts"]={}
        with (out/"paired_selection_per_sector.jsonl").open("w",encoding="utf-8") as stream:
            for y,items in sel.items():
                comparison=b.baselines(items)
                comparison["direct_ovation"]=[];comparison["ovation_residual_interpolation"]=[]
                for r,g,s,qs,_ in items:
                    root,_=by_case[r["case"]]
                    prior=read_prior(args.old_prior_root,r,old_index[r["case"]]) if root==args.data_root else read_prior(out,r,new_index[r["case"]])
                    for w,q in enumerate(qs):
                        if not q.any():continue
                        for name,pred in (("direct_ovation",prior),("ovation_residual_interpolation",residual_interp(g,s,q,prior))):
                            comparison[name].append(dict(case=r["case"],width=w,**b.metrics(pred,g,q)))
                comparison["expanded_direct_unet"]=b.evaluate(model,exp.loader(items),device)
                report["paired_results"][y]={name:b.aggregate(rows) for name,rows in comparison.items()}
                report["paired_contrasts"][y]={name:exp.contrast(comparison["expanded_direct_unet"],comparison[name])
                    for name in ("periodic_interpolation","direct_ovation","ovation_residual_interpolation")}
                for name,rows in comparison.items():
                    for r in rows:stream.write(json.dumps(dict(year=y,method=name,**r),allow_nan=False)+"\n")
                stream.flush();p.write_json(dest,report)
        report["status"]="prior_and_baselines_complete"
    except Exception as exc:
        import traceback
        report["status"]="blocked";report["errors"].append(type(exc).__name__+": "+str(exc));report["traceback"]=traceback.format_exc()
    finally:p.write_json(dest,report)
    print("Return only:",dest,report["status"],flush=True)
    if report["status"]=="blocked":raise SystemExit(2)

if __name__=="__main__":main()
