#!/usr/bin/env python3
# 扩展样本的一致性
# 方法　沿用已审查的质控规则，检查扩展年份数据版本、轨道覆盖和训练验证边界。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage6a_expand_data.py

"""Stage 6a.2: extend the real-domain direct-model development corpus.
2010-2014 train; 2015 later validation. 2007 validation stays unchanged.
Do not open 2008/2009/2016 flux, fit a scaler, train or modify old corpus.
Use the reviewed Stage5b QC policy; new product versions are rejected visibly.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage6a_expand_data.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import json
import os
import shutil
import sys
from collections import Counter,defaultdict
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import stage5b_prepare as p
import stage5b_full as qc

REPORT_SHA="9c2e2f196d5899764c6544b8e8e116c61139f03ffc2f9996cd48c0ced3c477b7"
YEARS={2010:5026,2011:5032,2012:4935,2013:5017,2014:5070,2015:4993}

def role_for(y):
    p.require(y in YEARS,"Outside expansion development years")
    return "train" if y<2015 else "validation"

def partition(records,case_name):
    # Avoid the exact case-name overwrite found in 2006/2007.
    # Same start/orbit with different end may be overlapping acquisitions;
    # quarantine the whole group instead of treating them as independent.
    groups=defaultdict(list)
    for r in records:groups[case_name(r)].append(r)
    clean=[];collisions=[]
    for name,group in sorted(groups.items()):
        if len(group)==1:clean.append(group[0])
        else:collisions.extend(group)
    return clean,collisions

def self_test():
    qc.self_test()
    r=[{"case":"a","end":1},{"case":"a","end":2},{"case":"b","end":3}]
    a,b=partition(r,lambda x:x["case"])
    assert len(a)==1 and a[0]["case"]=="b" and len(b)==2
    assert role_for(2014)=="train" and role_for(2015)=="validation"
    for y in (2007,2008,2009,2016):
        try:role_for(y)
        except ValueError:pass
        else:raise AssertionError("Forbidden year")
    print("6a.2 split and collision tests PASS")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--baseline",type=Path,default=p.OUT/"stage6a_direct_v3/stage6a_summary.json")
    ap.add_argument("--edr-root",type=Path,default=p.EDR)
    ap.add_argument("--cdf-root",type=Path,default=p.CDF)
    ap.add_argument("--output-root",type=Path,default=p.OUT/"6a_expanded_corpus")
    args=ap.parse_args()
    if args.self_test:self_test();return
    p.require(p.sha(args.baseline)==REPORT_SHA,"Use the reviewed successful Stage6a report")
    previous=json.loads(args.baseline.read_text())
    p.require(previous["status"]=="direct_complete" and not previous["errors"] and previous["reserved_years_opened"] is False,"Baseline gate")
    out=args.output_root.resolve()
    p.require(out!=p.ROOT and p.ROOT not in out.parents and not out.exists(),"Use a new independent output directory")
    out.parent.mkdir(parents=True,exist_ok=True)
    p.require(shutil.disk_usage(out.parent).free>3*1024**3,"Need >3 GiB free disk")
    out.mkdir()
    dest=out/"stage6a_expand_summary.json"
    report={"stage":"6a.2","status":"running","utc":datetime.now(timezone.utc).isoformat(),
        "script_sha256":p.sha(Path(__file__)),"baseline_summary_sha256":REPORT_SHA,
        "baseline_checkpoint_sha256":previous["checkpoint_sha256"],
        "qc_policy":qc.QC_POLICY,"split":{"train":list(range(2010,2015)),"validation":[2015],
        "frozen":[2008,2009,2016]},"reserved_years_opened":False,"prior_generated":False,
        "output_root":str(out),"years":{},"months":[],"errors":[]}
    manifest=out/"manifest.jsonl"
    try:
        sys.path.insert(0,str(p.DIAG));sys.path.insert(0,str(p.BATCH));sys.path.insert(0,str(p.ROOT))
        from stage5a_training_feasibility import catalog
        from prepare_multievent_ssusi import case_name,native_to_centered
        from netCDF4 import Dataset
        with manifest.open("w",encoding="utf-8") as mf:
            for y,expected in YEARS.items():
                role=role_for(y)
                # Check filename-only inventory against the reviewed report.
                paths=sum(1 for f in (args.edr_root/str(y)).rglob("*.nc") if "edr-aurora" in f.name.lower())
                p.require(paths==expected,"Additional-year inventory changed: "+str(y))
                records,cat=catalog(args.edr_root,y)
                eligible=[r for r in records if r["end"].year==y and r["end"].month==r["start"].month]
                clean,collisions=partition(eligible,case_name)
                yr={"role":role,"edr_paths":paths,"catalog":cat,"month_boundary_excluded":len(records)-len(eligible),
                    "collision_rows":len(collisions),"collision_examples":[{"case":case_name(r),"start":r["start"].isoformat(),"end":r["end"].isoformat(),"source":str(r["path"])} for r in collisions[:8]],
                    "eligible_unique":len(clean),"counts":{}}
                report["years"][str(y)]=yr
                for r in collisions:
                    mf.write(json.dumps({"case":case_name(r),"role":role,"month":r["start"].strftime("%Y-%m"),"start":r["start"].isoformat(),
                        "end":r["end"].isoformat(),"source":str(r["path"]),"qc_status":"identity_collision"},allow_nan=False)+"\n")
                for m in range(1,13):
                    month=f"{y}-{m:02d}"
                    subset=sorted([r for r in clean if r["start"].month==m],key=lambda r:(r["start"],r["orbit"]))
                    ticks,x,omni=p.raw_omni(args.cdf_root,y,m)
                    folder=out/role/month;folder.mkdir(parents=True)
                    np.savez_compressed(folder/"omni_raw.npz",utc_seconds=ticks,values=x)
                    row={"month":month,"role":role,"omni":omni,"omni_npz_sha256":p.sha(folder/"omni_raw.npz"),
                        "candidates":len(subset),"counts":{},"support_stats":{},"products":{},
                        "failure_histogram":{},"failure_examples":[]}
                    report["months"].append(row)
                    counts=Counter();stats=Counter();products=Counter();failures=Counter();max_flux=0.
                    for r in subset:
                        case=case_name(r)
                        entry={"case":case,"role":role,"month":month,"start":r["start"].isoformat(),
                            "end":r["end"].isoformat(),"source":str(r["path"])}
                        counts["processed"]+=1
                        try:
                            result,meta,status=qc.read_qc(r,native_to_centered)
                            entry.update(metadata=meta,qc_status=status)
                            products["|".join(meta[k] for k in ("DATA_PRODUCT_VERSION","DATA_PRODUCT_REVISION","DATA_DOCUMENTATION_VERSION","SOFTWARE_VERSION","CALIBRATION_TABLES_NAMES"))]+=1
                            if result is None:counts[status]+=1
                            else:
                                g,s,c,a=result
                                q,centers,opts=p.holdouts(s,case)
                                v,n,solar=p.match_interval(r["start"],r["end"],ticks,x)
                                entry.update(stats=a,solar_status=solar,solar_ticks=n,
                                    mask_target_counts=[int(t.sum()) for t in q],mask_candidate_counts=opts)
                                if not q.any():counts["no_eligible_mask"]+=1
                                else:
                                    # Missing prior explicitly represented; no expensive prior
                                    # generation until the expanded corpus is accepted.
                                    prior=np.full((80,96),np.nan,np.float32)
                                    entry["prior_status"]="pending_generation" if solar=="raw_complete" else "no_raw_omni"
                                    file=folder/(case+".npz");tmp=folder/(case+".tmp.npz")
                                    p.require(not file.exists(),"Unexpected output collision")
                                    np.savez_compressed(tmp,flux=g,observed=s,native_count=c,holdout=q,
                                        holdout_centers_h=centers,solar=v,prior=prior,mlat=p.LAT,mlt=p.MLT)
                                    qc.validate_saved(tmp,g,s,c,q,v,prior)
                                    entry["source_sha256"]=p.sha(r["path"])
                                    os.replace(tmp,file)
                                    entry.update(npz=str(file.relative_to(out)),npz_sha256=p.sha(file))
                                    counts["prepared"]+=1
                                    counts["raw_omni_paired"]+=int(solar=="raw_complete")
                                    counts["all_three_masks"]+=int(q.any(axis=(1,2)).all())
                                    for i,w in enumerate(p.WIDTHS):counts[f"mask_{w}h"]+=int(q[i].any())
                                    for k,val in a.items():
                                        if k!="max_flux":stats[k]+=val
                                    max_flux=max(max_flux,a["max_flux"])
                        except Exception as exc:
                            msg=type(exc).__name__+": "+str(exc)
                            entry.update(qc_status="processing_error",error=msg)
                            counts["processing_error"]+=1;failures[msg]+=1
                            if len(row["failure_examples"])<5:
                                example={"case":case,"error":msg}
                                # Read only metadata for a rejected new product; do not relax QC.
                                try:
                                    with Dataset(str(r["path"]),"r") as ds:
                                        example["metadata"]={k:str(ds.getncattr(k)) for k in ("MISSION","DATA_PRODUCT_TYPE","DATA_PRODUCT_VERSION","DATA_DOCUMENTATION_VERSION","SOFTWARE_VERSION","CALIBRATION_TABLES_NAMES") if k in ds.ncattrs()}
                                        if "ENERGY_FLUX_NORTH_MAP" in ds.variables:
                                            example["flux_units"]=str(getattr(ds.variables["ENERGY_FLUX_NORTH_MAP"],"UNITS",""))
                                except Exception as inner:example["metadata_error"]=str(inner)
                                row["failure_examples"].append(example)
                        mf.write(json.dumps(entry,ensure_ascii=False,allow_nan=False)+"\n")
                    mf.flush()
                    row.update(counts=dict(counts),support_stats=dict(stats),products=dict(products),
                        failure_histogram=dict(failures),max_flux=max_flux)
                    yr["counts"]=dict(sum((Counter(a["counts"]) for a in report["months"] if a["month"].startswith(str(y)+"-")),Counter()))
                    report["counts"]={role:dict(sum((Counter(a["counts"]) for a in report["months"] if a["role"]==role),Counter())) for role in ("train","validation")}
                    p.write_json(dest,report)
                    print(month,dict(counts),"OMNI",omni["status"],flush=True)
        report["manifest_sha256"]=p.sha(manifest)
        report["manifest_rows"]=sum(1 for line in manifest.open(encoding="utf-8") if line.strip())
        report["total_npz_bytes"]=sum(f.stat().st_size for f in out.rglob("*.npz"))
        p.require(all(report["counts"][r].get("prepared",0)>0 for r in ("train","validation")),"Empty expansion split; inspect product QC failures")
        report["status"]="expanded_prepared"
    except Exception as e:
        import traceback
        report["status"]="blocked";report["errors"].append(type(e).__name__+": "+str(e));report["traceback"]=traceback.format_exc()
    finally:p.write_json(dest,report)
    print("Return only:",dest,report["status"])
    if report["status"]=="blocked":raise SystemExit(2)

if __name__=="__main__":main()
