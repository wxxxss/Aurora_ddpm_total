#!/usr/bin/env python3
# 开发集小样本可用性
# 方法　按时间选择轨道、对齐太阳风并构造留出扇区，检查输入可用性。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage5b_prepare.py

"""V2 Stage 5b.1: build a development-only SSUSI/OMNI pilot.
No training, no scaler fitting, no reserved-year flux access, no V1 writes.
Default six time-selected acquisitions/month; --full builds all development
candidates into a DIFFERENT output directory after pilot review.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage5b_prepare.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = Path("/home/docker/data/private/AuroraData")
EDR = BASE / "real_aurora_data_ssusi/f16"
CDF = Path("/home/docker/data/ro-share/omni/omni_cdaweb/hro2_5min")
OUT = BASE / "aurora_v2"
DIAG = ROOT / "paper_modif/Second_revision/Model_Diagnostic"
BATCH = ROOT / "paper_modif/Second_revision/R2-1_R2-2_R2-3_R3-3_R3-4_R3-5"
STAGE5A_SHA = "b5fefbf47eb0c34f7efa1f6f338b54d1638e2f136665c8e0ba3b5cb607a4ddb9"
FIELDS = ("Bx","By","Bz","V","P")
MONTHS = [(2006,m,"train") for m in range(2,13)] + [(2007,m,"validation") for m in range(1,13)]
LAT = np.linspace(50.,90.,80)
MLT = np.arange(96)*.25
WIDTHS = (1,2,4)
# Broad sanity bounds plus official CDF FILLVAL/VALIDMIN/MAX when present.
# Not a scaler, not a storm-selection rule. No interpolation.
LO = np.array([-1000.,-1000.,-1000.,0.,0.])
HI = np.array([1000.,1000.,1000.,3000.,1000.])

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()

def write_json(path,obj):
    tmp=path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)

def text_attrs(obj,names):
    return {k:str(getattr(obj,k))[:500] for k in names if k in obj.ncattrs()}

def read_edr(path,gridder):
    from netCDF4 import Dataset
    keys=("ENERGY_FLUX_NORTH_MAP","LATITUDE_GEOMAGNETIC_GRID_MAP","MLT_GRID_MAP","UT_N")
    with Dataset(str(path),"r") as ds:
        def arr(k):
            return np.asarray(np.ma.asarray(ds.variables[k][:],dtype=np.float64).filled(np.nan)).squeeze()
        f,lat,mlt,ut=map(arr,keys)
        meta={"global":text_attrs(ds,ds.ncattrs()),
              "variables":{k:text_attrs(ds.variables[k],ds.variables[k].ncattrs()) for k in keys},
              "possible_qc_variables":{k:{"dimensions":list(v.dimensions),"shape":list(v.shape),
                  "attrs":text_attrs(v,v.ncattrs())} for k,v in ds.variables.items()
                  if any(s in k.lower() for s in ("quality","flag","status","valid","error","uncert"))}}
    require(f.shape==lat.shape==mlt.shape==ut.shape,"Native shape mismatch")
    supported=np.isfinite(ut)&(ut>0)&np.isfinite(f)&np.isfinite(lat)&np.isfinite(mlt)&(lat>=50)&(lat<=90)
    # Reject native negative values and invalid MLT before averaging.
    # Keep finite nonnegative high flux, including valid zeros.
    bad=supported&((f<0)|(mlt<0)|(mlt>24))
    clean=np.where(bad,np.nan,f)
    g,s,c,a=gridder(clean,lat,mlt,ut)
    s=s.astype(bool)
    require(g.shape==s.shape==c.shape==(80,96),"Grid shape")
    require(np.array_equal(s,c>0) and np.isfinite(g[s]).all() and np.isnan(g[~s]).all(),"Support inconsistency")
    require(s.any() and (g[s]>=0).all(),"No valid nonnegative support")
    audit={"support_n":int(s.sum()),"native_excluded_negative_or_mlt":int(bad.sum()),
           "zero_n":int((g[s]==0).sum()),"ge1_n":int((g[s]>=1).sum()),
           "above_v1_cap_n":int((g[s]>8.940529639942783).sum()),
           "max_flux":float(g[s].max()),"raw_valid_samples":a["raw_valid_samples"]}
    return g,s,c,audit,meta

def holdouts(support,case):
    # Geometry-only selection. Q never depends on observed brightness.
    # Native support S stored for supervision; model sees K=S&~Q, not S or Q.
    q=np.zeros((3,80,96),bool)
    centers=np.full(3,np.nan,np.float32)
    counts=[]
    band=(LAT>=60)&(LAT<=80)
    for i,w in enumerate(WIDTHS):
        options=[]
        for center in np.arange(0,24,.5):
            d=(MLT-center+12)%24-12
            region=band[:,None]&((d>=-w/2)&(d<w/2))[None,:]
            target=region&support
            n=int(target.sum())
            if n>=20 and n/region.sum()>=.5 and int(support.sum())-n>=20:
                options.append((center,target))
        counts.append(len(options))
        if options:
            seed=int.from_bytes(hashlib.sha256((case+":"+str(w)).encode()).digest()[:8],"little")
            j=int(np.random.default_rng(seed).integers(len(options)))
            centers[i],q[i]=options[j]
    return q,centers,counts

def month_ticks(y,m):
    a=np.datetime64(f"{y}-{m:02d}-01","m")
    b=(a.astype("datetime64[M]")+1).astype("datetime64[m]")
    return np.arange(a,b,np.timedelta64(5,"m")).astype("datetime64[s]").astype(np.int64)

def match_interval(start,end,ticks,x):
    a=int(np.datetime64(start,"s").astype(np.int64))
    b=int(np.datetime64(end,"s").astype(np.int64))
    wanted=np.arange(((a+299)//300)*300,(b//300)*300+1,300,dtype=np.int64)
    empty=np.full(5,np.nan,np.float32)
    if len(wanted)<2:return empty,0,"too_few_ticks"
    idx=np.searchsorted(ticks,wanted)
    if (idx>=len(ticks)).any() or not np.array_equal(ticks[idx],wanted):
        return empty,len(wanted),"missing_ticks"
    z=x[idx]
    if not np.isfinite(z).all():return empty,len(wanted),"invalid_raw_ticks"
    return z.mean(axis=0).astype(np.float32),len(wanted),"raw_complete"

def clean_channel(values,attrs,lo,hi,strict_positive=False):
    v=np.asarray(values,dtype=np.float64).reshape(-1).copy()
    valid=np.isfinite(v)&(v>=lo)&(v<=hi)
    if strict_positive:valid &= v>0
    for key,op in (("FILLVAL","neq"),("VALIDMIN","min"),("VALIDMAX","max")):
        if key in attrs:
            a=np.asarray(attrs[key],dtype=float).reshape(-1)
            require(len(a)==1 and np.isfinite(a[0]),"Unexpected CDF validity attribute "+key)
            if op=="neq":valid &= v!=a[0]
            elif op=="min":valid &= v>=a[0]
            else:valid &= v<=a[0]
    v[~valid]=np.nan
    return v

def raw_omni(root,y,m):
    ticks=month_ticks(y,m)
    x=np.full((len(ticks),5),np.nan,np.float32)
    pattern=f"omni_hro2_5min_{y}{m:02d}01_v*.cdf"
    candidates=sorted(set(root.glob(pattern))|set((root/str(y)).glob(pattern)))
    info={"status":"missing_cdf","candidates":[str(p) for p in candidates],"expected_ticks":len(ticks)}
    if not candidates:return ticks,x,info
    if len(candidates)!=1:
        info["status"]="ambiguous_cdf_version";return ticks,x,info
    path=candidates[0]
    try:
        import cdflib
        c=cdflib.CDF(str(path))
        try:
            ci=c.cdf_info()
            names=set(ci.rVariables)|set(ci.zVariables)
            speed="flow_speed" if "flow_speed" in names else "V"
            mapping=("BX_GSE","BY_GSM","BZ_GSM",speed,"Pressure")
            require(set(mapping+("Epoch",)).issubset(names),"Missing HRO2 fields")
            utc=np.asarray(cdflib.cdfepoch.to_datetime(c.varget("Epoch")),dtype="datetime64[ns]").reshape(-1)
            require(len(utc)>0 and not np.isnat(utc).any(),"Bad Epoch")
            t=utc.astype("datetime64[s]").astype(np.int64)
            require(np.array_equal(utc,utc.astype("datetime64[s]").astype("datetime64[ns]")),"Subsecond Epoch")
            require(np.all(np.diff(t)>0) and np.all(t%300==0),"Duplicate/reversed/off-grid Epoch")
            idx=np.searchsorted(ticks,t)
            require(np.all(idx<len(ticks)) and np.array_equal(ticks[idx],t),"Epoch outside calendar month")
            attrs={}
            for j,k in enumerate(mapping):
                a=c.varattsget(k)
                v=clean_channel(c.varget(k),a,LO[j],HI[j],j==3)
                require(len(v)==len(t),"CDF field length mismatch")
                x[idx,j]=v.astype(np.float32)
                attrs[k]={k2:str(a[k2]) for k2 in ("FILLVAL","VALIDMIN","VALIDMAX","UNITS") if k2 in a}
            info.update(status="raw_cdf_parsed",source=str(path),source_sha256=sha(path),
                        fields=dict(zip(FIELDS,mapping)),attributes=attrs,source_ticks=len(t),
                        fully_valid_ticks=int(np.isfinite(x).all(axis=1).sum()),
                        invalid_by_field={k:int((~np.isfinite(x[:,j])).sum()) for j,k in enumerate(FIELDS)})
        finally:
            if hasattr(c,"close"):c.close()
    except Exception as e:
        x[:]=np.nan
        info.update(status="invalid_cdf",error=type(e).__name__+": "+str(e))
    return ticks,x,info

def self_test():
    s=np.ones((80,96),bool)
    q,c,n=holdouts(s,"test")
    assert q.shape==(3,80,96) and (q.sum(axis=(1,2))>0).all()
    assert np.array_equal(q,holdouts(s,"test")[0])
    for target in q:
        k=s&~target
        truth=np.arange(7680).reshape(80,96).astype(float)
        altered=truth.copy();altered[target]=1e8
        assert np.array_equal(np.where(k,truth,0),np.where(k,altered,0))
        assert not (k&target).any() and np.array_equal(k|target,s)
    assert not holdouts(np.zeros((80,96),bool),"empty")[0].any()
    t=month_ticks(2006,2); x=np.ones((len(t),5))
    a="2006-02-01T00:01:00";b="2006-02-01T00:16:00"
    v,n,st=match_interval(a,b,t,x)
    assert st=="raw_complete" and n==3 and np.all(v==1)
    x[2,0]=np.nan
    assert match_interval(a,b,t,x)[2]=="invalid_raw_ticks"
    assert match_interval(a,b,np.delete(t,2),np.delete(x,2,axis=0))[2]=="missing_ticks"
    assert np.isnan(clean_channel([1,9999,-1],{"FILLVAL":9999},0,10000)[1:]).all()
    assert len(MONTHS)==23 and all(y<2008 and (y,m)!=(2006,1) for y,m,_ in MONTHS)
    print("5b.1 synthetic mask, leakage, calendar, CDF fill and interval tests PASS")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--full",action="store_true")
    p.add_argument("--edr-root",type=Path,default=EDR)
    p.add_argument("--cdf-root",type=Path,default=CDF)
    p.add_argument("--stage5a",type=Path,default=DIAG/"results/stage5a_summary.json")
    p.add_argument("--output-root",type=Path)
    args=p.parse_args()
    if args.self_test:self_test();return
    out=args.output_root or OUT/("5b_full" if args.full else "5b_pilot")
    # Refuse to write inside the historical project or an existing output.
    out=out.resolve()
    require(out!=ROOT and ROOT not in out.parents,"Output must be outside repository")
    require(not out.exists(),"Output exists; choose a fresh --output-root, do not overwrite")
    # Require intact previously reviewed pilot before a full run.
    if args.full:
        gate=json.loads((OUT/"5b_pilot/stage5b_summary.json").read_text())
        require(gate["status"]=="pilot_complete" and gate["counts"]["train"]["prepared"]>0 and
                gate["counts"]["validation"]["prepared"]>0,"Review completed pilot first")
    out.mkdir(parents=True,exist_ok=False)
    report={"stage":"5b.1","status":"running","mode":"full" if args.full else "pilot",
            "utc":datetime.now(timezone.utc).isoformat(),"output_root":str(out),
            "script_sha256":sha(Path(__file__)),"errors":[],"months":[],
            "counts":{k:dict(candidates=0,selected=0,prepared=0,raw_omni_paired=0,
                           all_three_masks=0,paired_all_three_masks=0,failed=0) for k in ("train","validation")},
            "quality_scope":"Provisional native support/finite/nonnegative and CDF metadata QC; SSUSI product-specific flag semantics and flux units need review before training.",
            "prior_scope":"Existing OVATION file headers only; not time/grid authenticated. No prior arrays or training yet.",
            "reserved_years_opened":False}
    dest=out/"stage5b_summary.json"
    try:
        require(sha(args.stage5a)==STAGE5A_SHA,"Use reviewed Stage5a JSON")
        old=json.loads(args.stage5a.read_text())
        require(old["status"]=="complete" and not old["errors"],"Stage5a gate")
        report["stage5a_sha256"]=STAGE5A_SHA
        sys.path.insert(0,str(DIAG));sys.path.insert(0,str(BATCH))
        from stage5a_training_feasibility import catalog
        from prepare_multievent_ssusi import select_acquisitions,case_name,native_to_centered
        catalogs={y:catalog(args.edr_root,y) for y in (2006,2007)}
        for y,m,role in MONTHS:
            month=f"{y}-{m:02d}"
            records=[r for r in catalogs[y][0] if r["start"].month==m and r["end"].year==y and r["end"].month==m]
            records.sort(key=lambda r:(r["start"],r["orbit"]))
            selected=records if args.full else select_acquisitions(records,month,6,24,False)[0]
            ticks,x,omni=raw_omni(args.cdf_root,y,m)
            row={"month":month,"role":role,"candidates":len(records),"selected":len(selected),
                 "omni":omni,"cases":[],"failures":[],"metadata_examples":{},
                 "prior":{}}
            report["months"].append(row)
            counter=report["counts"][role];counter["candidates"]+=len(records);counter["selected"]+=len(selected)
            prior=BASE/"generated_aurora_data"/f"{y}_omni_aurora"/f"aurora_img_{y}{m:02d}01.npy"
            try:
                a=np.load(prior,mmap_mode="r",allow_pickle=False)
                row["prior"]={"file":str(prior),"shape":list(a.shape),"dtype":str(a.dtype),"status":"header_only"}
                del a
            except Exception as e:
                row["prior"]={"file":str(prior),"status":"absent_or_invalid","reason":str(e)}
            # Store only development data. No loading or copying old target arrays.
            folder=out/role/month;folder.mkdir(parents=True)
            np.savez_compressed(folder/"omni_raw.npz",utc_seconds=ticks,values=x)
            for r in selected:
                case=case_name(r)
                try:
                    g,s,c,a,meta=read_edr(r["path"],native_to_centered)
                    q,centers,options=holdouts(s,case)
                    v,n,status=match_interval(r["start"],r["end"],ticks,x)
                    # Fixed evaluation masks for pilot; later training draws masks
                    # dynamically from S. Do not provide S/Q to the model.
                    file=folder/(case+".npz")
                    tmp=folder/(case+".tmp.npz")
                    np.savez_compressed(tmp,flux=g,observed=s,native_count=c,
                        holdout=q,holdout_centers_h=centers,solar=v,mlat=LAT,mlt=MLT)
                    with np.load(tmp,allow_pickle=False) as check:
                        require(np.array_equal(check["observed"],s) and
                                np.array_equal(check["native_count"],c) and
                                np.array_equal(check["holdout"],q) and
                                np.array_equal(check["flux"],g,equal_nan=True) and
                                np.array_equal(check["solar"],v,equal_nan=True),"NPZ roundtrip mismatch")
                    source_hash=sha(r["path"])
                    os.replace(tmp,file)
                    version_attrs={k:v for k,v in meta["global"].items() if any(s in k.lower() for s in ("version","revision","software","description","product"))}
                    signature=hashlib.sha256(json.dumps({"product":version_attrs,"variables":meta["variables"],
                        "possible_qc_variables":meta["possible_qc_variables"]},sort_keys=True).encode()).hexdigest()
                    if signature not in row["metadata_examples"]:
                        row["metadata_examples"][signature]=meta
                    entry={"case":case,"start":r["start"].isoformat(),"end":r["end"].isoformat(),
                           "source":str(r["path"]),"source_sha256":source_hash,
                           "npz":str(file.relative_to(out)),"npz_sha256":sha(file),
                           "metadata_signature":signature,"stats":a,"solar_status":status,"solar_ticks":n,
                           "mask_target_counts":[int(t.sum()) for t in q],"mask_candidate_counts":options}
                    row["cases"].append(entry)
                    counter["prepared"]+=1
                    paired=status=="raw_complete";all_masks=bool(q.any(axis=(1,2)).all())
                    counter["raw_omni_paired"]+=int(paired)
                    counter["all_three_masks"]+=int(all_masks)
                    counter["paired_all_three_masks"]+=int(paired and all_masks)
                except Exception as e:
                    counter["failed"]+=1
                    row["failures"].append({"case":case,"error":type(e).__name__+": "+str(e)})
            row["omni_npz_sha256"]=sha(folder/"omni_raw.npz")
            write_json(dest,report)
            print(month,role,"prepared",len(row["cases"]),"of",len(selected),"OMNI",omni["status"],flush=True)
        require(all(report["counts"][k]["prepared"]>0 for k in ("train","validation")),"No prepared data in a development split")
        report["status"]="full_prepared" if args.full else "pilot_complete"
    except Exception as e:
        report["status"]="blocked";report["errors"].append(type(e).__name__+": "+str(e))
    finally:
        write_json(dest,report)
    print(json.dumps({k:report[k] for k in ("status","counts","errors")},indent=2))
    print("Return only:",dest)
    if report["status"]=="blocked":raise SystemExit(2)

if __name__=="__main__":main()
