#!/usr/bin/env python3
# 真实 SSUSI 训练可行性
# 方法　按候选年份扫描数据覆盖和有效性，评估训练、验证与保留年份划分。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　paper_modif/Second_revision/Model_Diagnostic/stage5a_training_feasibility.py

"""Stage 5a: real SSUSI training feasibility, no training or new datasets.

Provisional calendar split: train Feb-Dec 2006, validation 2007, reserved
test 2008. All 2005 and January 2006 excluded from development. 2009 reserve.
Only scan filenames in reserved test year; do not inspect flux or tune on it.
Audit a fixed time-selected sample in each development month in memory.
Only one JSON is written. Missing OMNI is reported, not silently filled.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'paper_modif/Second_revision/Model_Diagnostic/stage5a_training_feasibility.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import stage1_preflight as s1

HERE=Path(__file__).resolve().parent
STAGE4_SHA="2dfc1bb291a3f16d7efb415897d6e97e970a425ae84fe59db380786b1dacfe35"
sys.path.insert(0,str(s1.BATCH))
from prepare_multievent_ssusi import parse_edr_filename, select_acquisitions, case_name, read_raw, native_to_centered
require=s1.require
YEARS=(2006,2007,2008,2009)
FIELDS=s1.FIELDS

def role(y,m):
    if y==2006:return "excluded_historical" if m==1 else "train_candidate"
    return {2007:"validation_candidate",2008:"reserved_test",2009:"untouched_reserve"}[y]

def write(path,r):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def catalog(root,y):
    files=sorted((root/str(y)).rglob("*.nc"))
    grouped={};bad=0;outside=0
    for p in files:
        if "edr-aurora" not in p.name.lower():continue
        try:
            r=parse_edr_filename(p)
            if r is None:raise ValueError("Unparsed EDR")
            if r["start"].year!=y:outside+=1;continue
            # Deduplicate file versions by acquisition identity, not by brightness.
            key=(r["start"],r["end"],r["orbit"])
            grouped.setdefault(key,[]).append(r)
        except (ValueError,OverflowError):
            bad+=1
    # A duplicate is not automatically identical data. Do not choose one version silently.
    unique=[v[0] for v in grouped.values() if len(v)==1]
    return unique,{"nc_paths":len(files),"unique_nonduplicate_acquisitions":len(unique),
                   "duplicate_acquisition_keys":sum(len(v)>1 for v in grouped.values()),
                   "invalid_filename_n":bad,"outside_directory_year_n":outside}

def omni_index(path,y,m):
    a=np.load(path,allow_pickle=False)
    require(a.dtype.names and {"utc",*FIELDS}.issubset(a.dtype.names),"Missing OMNI schema")
    t=np.asarray(a["utc"],dtype="datetime64[s]")
    require(t.ndim==1 and len(t)>1 and not np.isnat(t).any(),"Invalid OMNI times")
    ticks=t.astype(np.int64)
    require(np.all(np.diff(ticks)>0),"OMNI times not strictly increasing")
    start=np.datetime64(f"{y}-{m:02d}-01","s")
    end=(start.astype("datetime64[M]")+1).astype("datetime64[s]")
    require(np.all((t>=start)&(t<end)),"OMNI timestamps outside requested month")
    require(np.all(np.diff(ticks)%300==0),"Not on a common five-minute cadence")
    require(np.all(ticks%300==0),"OMNI timestamps not aligned to UTC five-minute grid")
    x=np.column_stack([np.asarray(a[f],dtype=np.float64).reshape(-1) for f in FIELDS])
    require(x.shape==(len(t),5),"Invalid OMNI field dimensions")
    # Detect obvious raw OMNI fill/sentinel values. These broad limits are QC,
    # not model scaler clipping; exact raw source and gap lineage still required.
    valid=np.isfinite(x).all(axis=1)&(np.abs(x[:,:3])<1000).all(axis=1)&(x[:,3]>0)&(x[:,3]<3000)&(x[:,4]>=0)&(x[:,4]<1000)
    return ticks,valid,{"file":path.name,"sha256":s1.sha(path),"records":len(t),
                         "finite_plausible_rows":int(valid.sum()),"max_gap_s":int(np.diff(ticks).max())}

def qualified(r,ticks,valid):
    a=int(np.datetime64(r["start"],"s").astype(np.int64))
    b=int(np.datetime64(r["end"],"s").astype(np.int64))
    # Require every expected five-minute tick inside interval and coverage to
    # within one cadence at boundaries, not interpolation across missing ticks.
    expected=np.arange(((a+299)//300)*300,(b//300)*300+1,300,dtype=np.int64)
    if len(expected)<2:return False
    idx=np.searchsorted(ticks,expected)
    if np.any(idx>=len(ticks)):return False
    return bool(np.array_equal(ticks[idx],expected) and valid[idx].all())

def sample_grid(r):
    f,lat,mlt,ut,attrs=read_raw(r["path"])
    g,m,c,a=native_to_centered(f,lat,mlt,ut)
    m=m.astype(bool)
    require(g.shape==m.shape==(80,96) and np.array_equal(m,c>0),"Wrong grid/support")
    require(m.any() and np.isfinite(g[m]).all() and np.isnan(g[~m]).all(),"Invalid gridded support")
    require((g[m]>=0).all(),"Negative gridded flux; QC needed")
    v=g[m]
    # Only training/validation candidates are inspected. No dataset is written.
    return {"case":case_name(r),"support_n":int(m.sum()),"zero_fraction":float(np.mean(v==0)),
            "ge_1_n":int(np.sum(v>=1)),"above_old_cap_n":int(np.sum(v>8.940529639942783)),
            "flux":s1.describe(v),"source_sha256":s1.sha(r["path"]),
            "data_version":attrs.get("DATA_VERSION")}

def self_test():
    assert role(2006,1)=="excluded_historical" and role(2006,2)=="train_candidate"
    assert role(2007,1)=="validation_candidate" and role(2008,1)=="reserved_test"
    start=datetime(2006,2,1,0,1);end=datetime(2006,2,1,0,16)
    t=int(np.datetime64("2006-02-01T00:00:00","s").astype(np.int64))+np.arange(5)*300
    r={"start":start,"end":end}
    assert qualified(r,t,np.ones(5,dtype=bool))
    assert not qualified(r,np.delete(t,2),np.ones(4,dtype=bool))
    assert not qualified(r,t,np.array([1,1,0,1,1],dtype=bool))
    print("Stage 5a split and OMNI gap checks passed.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--stage4",type=Path,default=HERE/"results/stage4_summary.json")
    p.add_argument("--edr-root",type=Path,default=s1.DATA/"real_aurora_data_ssusi/f16")
    p.add_argument("--omni-root",type=Path,default=s1.DATA/"omni_real_data/omni_5min")
    p.add_argument("--samples-per-month",type=int,default=3)
    p.add_argument("--output",type=Path,default=HERE/"results/stage5a_summary.json")
    args=p.parse_args()
    if args.self_test:self_test();return
    report={"stage":"5a real-domain training feasibility","utc":datetime.now(timezone.utc).isoformat(),
            "status":"running","errors":[],"years":{},"months":[],
            "limits":["Provisional year split, not a final train/test manifest.",
                      "2005 and Jan 2006 excluded from development; 2008/2009 flux not opened.",
                      "Filename inventory does not establish raw scientific QC or independent geomagnetic storms.",
                      "Only time-selected samples of development months are gridded in memory; no guarantee of all-file quality.",
                      "OMNI checks use existing expected-path NPY only; missing/invalid files require source audit, no imputation.",
                      "Finite regular NPY may already contain interpolation; raw CDF gap provenance remains to be established.",
                      "No training, no normalization fit, no architecture changes, no test results."]}
    try:
        require(1<=args.samples_per_month<=10,"samples-per-month outside 1..10")
        report["stage4_sha256"]=s1.sha(args.stage4)
        require(report["stage4_sha256"]==STAGE4_SHA,"Use original reviewed stage4 report")
        a=json.loads(args.stage4.read_text())
        require(a["status"]=="complete" and not a["errors"] and len(a["rows"])==72 and len(a["synthetic_probes"])==8,"Stage4 gate failed")
        for y in YEARS:
            records,stats=catalog(args.edr_root,y)
            report["years"][str(y)]=stats
            for m in range(1,13):
                split=role(y,m)
                g=[r for r in records if r["start"].month==m and r["end"].year==y and r["end"].month==m]
                row={"month":f"{y}-{m:02d}","role":split,"within_month_unique_acquisitions":len(g)}
                report["months"].append(row)
                if split not in ("train_candidate","validation_candidate"):
                    continue
                candidates=[args.omni_root/str(y)/f"omni_{y}{m:02d}01_5min_gap_preserving.npy",
                            args.omni_root/str(y)/f"omni_{y}{m:02d}01_5min.npy"]
                path=next((q for q in candidates if q.is_file()),None)
                row["omni_status"]="missing_expected_npy"
                if path is not None:
                    try:
                        t,v,info=omni_index(path,y,m)
                        row["omni"]=info
                        row["omni_status"]="structural_qc_pass_provenance_unverified"
                        row["omni_qualified_acquisitions"]=sum(qualified(r,t,v) for r in g)
                    except Exception as e:
                        row["omni_status"]="invalid"
                        row["omni_error"]=type(e).__name__+": "+str(e)
                selected,_=select_acquisitions(g,row["month"],args.samples_per_month,24,False)
                row["grid_samples"]=[];row["sample_errors"]=[]
                for r in selected:
                    try:row["grid_samples"].append(sample_grid(r))
                    except Exception as e:row["sample_errors"].append({"case":case_name(r),"error":type(e).__name__+": "+str(e)})
                print(row["month"],split,"catalog",len(g),"OMNI",row["omni_status"],"grid pass",len(row["grid_samples"]),flush=True)
                write(args.output,report)
        report["summary"]={}
        for split in ("train_candidate","validation_candidate","reserved_test","untouched_reserve"):
            g=[r for r in report["months"] if r["role"]==split]
            report["summary"][split]={"catalog_acquisitions":sum(r["within_month_unique_acquisitions"] for r in g),
                "months_with_edr":sum(r["within_month_unique_acquisitions"]>0 for r in g),
                "months_with_omni_structural_qc":sum(r.get("omni_status")=="structural_qc_pass_provenance_unverified" for r in g),
                "omni_qualified_acquisitions":sum(r.get("omni_qualified_acquisitions",0) for r in g),
                "grid_samples_passed":sum(len(r.get("grid_samples",[])) for r in g),
                "grid_samples_failed":sum(len(r.get("sample_errors",[])) for r in g)}
        report["status"]="complete"
    except Exception as e:
        report["status"]="blocked";report["errors"].append(type(e).__name__+": "+str(e))
    finally:write(args.output,report)
    print(json.dumps({"status":report["status"],"summary":report.get("summary"),"errors":report["errors"],"output":str(args.output)},ensure_ascii=False,indent=2))
    if report["status"]!="complete":raise SystemExit(2)

if __name__=="__main__":main()
