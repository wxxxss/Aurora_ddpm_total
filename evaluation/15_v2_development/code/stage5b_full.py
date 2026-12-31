#!/usr/bin/env python3
# 电子能量通量质控
# 方法　按原生质量字段筛选样本，重网格并核对先验和观测支持。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage5b_full.py

"""Stage 5b.2: full development corpus with explicit electron-flux QC.
Build new event-level OVATION priors from raw complete 5-minute OMNI.
Does not read 2008/2009, modify V1, fit scalers or train.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage5b_full.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import stage5b_prepare as p

PILOT_SHA="b3b34643a53067eefb577e2d9ae191509f5cdc9b0c1c98ffd7dc7314025623ff"
EXPECTED={"train":4497,"validation":5003}
PREMODEL=p.BASE/"premodel/all_premodel_python.p"
QC_POLICY="electron_only_global_zero_proton_zero_v1"
PRIOR_POLICY="diff_plus_mono_at_acquisition_midpoint_mean_instantaneous_newell_Ec_periodic_regrid_v1"

def scalar_flag(x):
    a=np.asarray(np.ma.asarray(x,dtype=np.float64).filled(np.nan)).reshape(-1)
    p.require(a.size==1 and np.isfinite(a[0]) and a[0]>=0 and a[0]==int(a[0]),"Invalid global quality scalar")
    return int(a[0])

def filter_native(f,lat,mlt,ut,proton):
    p.require(f.shape==lat.shape==mlt.shape==ut.shape==proton.shape,"Native array shape mismatch")
    base=(np.isfinite(ut)&(ut>0)&np.isfinite(f)&np.isfinite(lat)&np.isfinite(mlt)&
          (lat>=50)&(lat<=90)&(mlt>=0)&(mlt<=24)&(f>=0))
    good=base&(proton==0)
    return np.where(good,f,np.nan),{
        "native_basic":int(base.sum()),"native_proton_one":int((base&(proton==1)).sum()),
        "native_proton_unknown":int((base&~np.isin(proton,[0,1])).sum()),
        "native_retained":int(good.sum())}

def read_qc(r,gridder):
    from netCDF4 import Dataset
    with Dataset(str(r["path"]),"r") as ds:
        def arr(k):
            return np.asarray(np.ma.asarray(ds.variables[k][:],dtype=np.float64).filled(np.nan)).squeeze()
        def attr(k):
            return str(ds.getncattr(k)) if k in ds.ncattrs() else ""
        meta={k:attr(k) for k in ("MISSION","DATA_PRODUCT_TYPE","DATA_PRODUCT_VERSION",
              "DATA_PRODUCT_REVISION","DATA_DOCUMENTATION_VERSION","SOFTWARE_VERSION",
              "CALIBRATION_TABLES_NAMES","CALIBRATION_PERIOD_VERSION","STARTING_TIME","STOPPING_TIME",
              "STARTING_ORBIT_NUMBER","STOPPING_ORBIT_NUMBER")}
        p.require(meta["MISSION"]=="F16" and meta["DATA_PRODUCT_TYPE"]=="EDR AURORA","Unexpected mission/product")
        p.require(meta["DATA_PRODUCT_VERSION"]=="0106" and meta["DATA_DOCUMENTATION_VERSION"]=="0124" and
                  meta["SOFTWARE_VERSION"]=="rel_8_2_0","Unreviewed product/document/software version")
        p.require(int(meta["STARTING_ORBIT_NUMBER"])==int(r["orbit"]) and int(meta["STOPPING_ORBIT_NUMBER"])==int(r["orbit"]),"Orbit metadata mismatch")
        for name,key in (("STARTING_TIME","start"),("STOPPING_TIME","end")):
            raw=datetime.strptime(meta[name],"%Y%j%H%M%S")
            # Only the already parsed, unambiguous midnight rollover is allowed.
            if key=="end" and r.get("filename_midnight_rollover") and raw.date()==r["start"].date():
                from datetime import timedelta
                raw+=timedelta(days=1)
            p.require(raw==r[key],"Acquisition time metadata mismatch")
        units=str(ds.variables["ENERGY_FLUX_NORTH_MAP"].getncattr("UNITS")).strip().lower()
        p.require(units=="ergs/s/cm2","Unexpected energy flux unit: "+units)
        flag=scalar_flag(ds.variables["DATA_QUALITY_GLOBAL"][:])
        meta["global_quality"]=flag
        if flag!=0:return None,meta,"nonzero_global_quality"
        f,lat,mlt,ut,pr=map(arr,("ENERGY_FLUX_NORTH_MAP","LATITUDE_GEOMAGNETIC_GRID_MAP","MLT_GRID_MAP","UT_N","PROTON_FLAG_NORTH"))
    clean,a=filter_native(f,lat,mlt,ut,pr)
    g,s,c,_=gridder(clean,lat,mlt,ut);s=s.astype(bool)
    p.require(g.shape==s.shape==c.shape==(80,96) and np.array_equal(s,c>0),"Grid mismatch")
    p.require(np.isfinite(g[s]).all() and np.isnan(g[~s]).all() and (g[s]>=0).all(),"Invalid support")
    if not s.any():return None,meta,"no_electron_support"
    a.update(support_n=int(s.sum()),zero_n=int((g[s]==0).sum()),ge1_n=int((g[s]>=1).sum()),
             above_v1_cap_n=int((g[s]>8.940529639942783).sum()),max_flux=float(g[s].max()))
    return (g,s,c,a),meta,"pass"

def newell(x):
    by,bz,v=x[:,1],x[:,2],x[:,3]
    return np.power(v,4/3)*np.power(np.hypot(by,bz),2/3)*np.power(np.abs(np.sin(np.arctan2(by,bz)/2)),8/3)

def regrid(lat,mlt,flux):
    lat=np.asarray(lat,float);mlt=np.asarray(mlt,float);f=np.asarray(flux,float)
    p.require(lat.shape==mlt.shape==f.shape==(80,96),"Unexpected OVATION grid shape")
    p.require(np.allclose(lat,p.LAT[:,None],atol=1e-5) and np.allclose(mlt,mlt[0][None,:],atol=1e-5),"Unexpected OVATION coordinates")
    xx=mlt[0]
    p.require(np.all(np.diff(xx)>0) and abs(xx[0])<1e-6,"Unexpected MLT coordinate sequence")
    p.require(np.isfinite(f).all(),"Nonfinite prior")
    # Local implementation reports 96 points INCLUDING 24. Merge duplicate
    # periodic endpoints, then interpolate onto the SSUSI quarter-hour centers.
    seam=float(np.max(np.abs(f[:,0]-f[:,-1]))) if np.isclose(xx[-1],24) else None
    if np.isclose(xx[-1],24):
        f=f.copy();f[:,0]=(f[:,0]+f[:,-1])/2;f=f[:,:-1];xx=xx[:-1]
    else:
        p.require(np.isclose(xx[-1],23.75) and np.allclose(xx,p.MLT),"Unknown MLT convention")
    g=np.stack([np.interp(p.MLT,xx,row,period=24) for row in f])
    return np.maximum(g,0).astype(np.float32),seam,int((g<0).sum())

def get_prior(models,r,ticks,x):
    a=int(np.datetime64(r["start"],"s").astype(np.int64));b=int(np.datetime64(r["end"],"s").astype(np.int64))
    z=x[(ticks>=a)&(ticks<=b)].astype(float)
    p.require(len(z)>=2 and np.isfinite(z).all(),"Prior requires complete OMNI interval")
    ec=float(newell(z).mean())
    d,m=models
    la,lt,fd=d.get_flux_for_time(r["midpoint"],ec)
    la2,lt2,fm=m.get_flux_for_time(r["midpoint"],ec)
    p.require(np.array_equal(la,la2) and np.array_equal(lt,lt2),"OVATION components differ in coordinates")
    g,seam,neg=regrid(la,lt,np.asarray(fd)+np.asarray(fm))
    p.require(np.isfinite(g).all(),"Invalid prior after regrid")
    return g,{"Ec_mean":ec,"midpoint":r["midpoint"].isoformat(),"n_ticks":len(z),
              "seam_max_abs_before_merge":seam,"negative_cells_clamped":neg,
              "prior_max":float(g.max())}

def validate_saved(path,g,s,c,q,v,prior):
    with np.load(path,allow_pickle=False) as z:
        for key,value in (("flux",g),("observed",s),("native_count",c),("holdout",q),("solar",v),("prior",prior)):
            p.require(np.array_equal(z[key],value,equal_nan=True),"Roundtrip "+key)
        for target in q:
            known=s&~target
            p.require(not (target&~s).any() and not (known&target).any(),"Mask leakage")
            p.require(not np.where(known,g,0)[target].any(),"Target passed to model input")

def self_test():
    p.self_test()
    f=np.array([[0.,9.,3.,4.,-1.,2.]])
    la=np.full_like(f,70);lt=np.full_like(f,12);ut=np.ones_like(f)
    g,a=filter_native(f,la,lt,ut,np.array([[0,1,np.nan,0,0,2.]]))
    assert np.array_equal(g,np.array([[0.,np.nan,np.nan,4.,np.nan,np.nan]]),equal_nan=True)
    assert a["native_retained"]==2 and a["native_proton_one"]==1 and a["native_proton_unknown"]==2
    assert scalar_flag(np.array(0))==0
    try:scalar_flag(np.array([0,1]))
    except ValueError:pass
    else:raise AssertionError("Invalid global flag accepted")
    l,t=np.meshgrid(p.LAT,np.linspace(0,24,96),indexing="ij")
    z=np.tile(np.cos(t[0]*np.pi/12)+2,(80,1))
    g,seam,n=regrid(l,t,z);assert g.shape==(80,96) and seam<1e-8 and n==0 and np.allclose(g[:,0],3)
    assert newell(np.array([[0.,0.,5.,400.,2.]]))[0]==0
    assert newell(np.array([[0.,0.,-5.,400.,2.]]))[0]>0
    print("5b.2 synthetic QC, coupling and periodic prior regrid PASS")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--pilot",type=Path,default=p.OUT/"5b_pilot/stage5b_summary.json")
    ap.add_argument("--edr-root",type=Path,default=p.EDR)
    ap.add_argument("--cdf-root",type=Path,default=p.CDF)
    ap.add_argument("--output-root",type=Path,default=p.OUT/"5b_full_qc")
    ap.add_argument("--no-prior",action="store_true",help="Build direct-model corpus only; prior remains explicitly missing")
    args=ap.parse_args()
    if args.self_test:self_test();return
    p.require(p.sha(args.pilot)==PILOT_SHA,"Pilot report fingerprint differs")
    old=json.loads(args.pilot.read_text())
    p.require(old["status"]=="pilot_complete" and old["errors"]==[] and old["reserved_years_opened"] is False,"Pilot gate")
    out=args.output_root.resolve()
    p.require(out!=p.ROOT and p.ROOT not in out.parents and not out.exists(),"Output must be new and outside repository")
    out.parent.mkdir(parents=True,exist_ok=True)
    p.require(shutil.disk_usage(out.parent).free>3*1024**3,"Need >3 GiB free disk before full build")
    out.mkdir()
    summary=out/"stage5b_full_summary.json"
    report={"stage":"5b.2","status":"running","utc":datetime.now(timezone.utc).isoformat(),
            "pilot_sha256":PILOT_SHA,"script_sha256":p.sha(Path(__file__)),"output_root":str(out),
            "qc_policy":QC_POLICY,"prior_policy":PRIOR_POLICY,"reserved_years_opened":False,
            "errors":[],"months":[],"prior_setup":{},"counts":{}}
    manifest=out/"manifest.jsonl"
    try:
        sys.path.insert(0,str(p.DIAG));sys.path.insert(0,str(p.BATCH));sys.path.insert(0,str(p.ROOT))
        from stage5a_training_feasibility import catalog
        from prepare_multievent_ssusi import case_name,native_to_centered
        catalogs={y:catalog(args.edr_root,y)[0] for y in (2006,2007)}
        # Check the complete candidate universe before reading any flux.
        groups={}
        for y,m,role in p.MONTHS:
            groups[(y,m,role)]=sorted([r for r in catalogs[y] if r["start"].month==m and
                r["end"].year==y and r["end"].month==m],key=lambda r:(r["start"],r["orbit"]))
        for role in EXPECTED:
            p.require(sum(len(v) for k,v in groups.items() if k[2]==role)==EXPECTED[role],"Candidate inventory changed: "+role)
        models=None
        if not args.no_prior:
            try:
                # The repository implementation otherwise generates a pickle in
                # the legacy directory. Refuse that implicit write. Existing
                # trusted local premodel coefficients only.
                p.require(PREMODEL.is_file(),"Trusted local OVATION coefficient pickle missing")
                from auroramaps import ovation as ao
                report["prior_setup"]={"coefficient_sha256":p.sha(PREMODEL),
                    "implementation_sha256":p.sha(Path(ao.__file__))}
                models=(ao.FluxEstimator("diff","electron energy flux"),ao.FluxEstimator("mono","electron energy flux"))
                report["prior_setup"]["status"]="ready"
            except Exception as e:
                report["prior_setup"]={"status":"unavailable","error":type(e).__name__+": "+str(e)}
        else:report["prior_setup"]={"status":"disabled"}
        with manifest.open("w",encoding="utf-8") as mf:
            for (y,m,role),records in groups.items():
                month=f"{y}-{m:02d}";ticks,x,omni=p.raw_omni(args.cdf_root,y,m)
                old_month=next(a for a in old["months"] if a["month"]==month)
                p.require(omni["status"]=="raw_cdf_parsed" and omni["source_sha256"]==old_month["omni"]["source_sha256"],"OMNI changed since pilot "+month)
                row={"month":month,"role":role,"candidates":len(records),"omni":omni,
                     "counts":{},"products":{},"global_flags":{},"support_stats":{},"examples":[],
                     "failure_examples":[]}
                report["months"].append(row)
                folder=out/role/month;folder.mkdir(parents=True)
                np.savez_compressed(folder/"omni_raw.npz",utc_seconds=ticks,values=x)
                cts=Counter();prod=Counter();flags=Counter();support=Counter();max_flux=0.;high_cases=[]
                for r in records:
                    case=case_name(r);entry={"case":case,"role":role,"month":month,
                        "start":r["start"].isoformat(),"end":r["end"].isoformat(),"source":str(r["path"])}
                    cts["processed"]+=1
                    try:
                        result,meta,status=read_qc(r,native_to_centered)
                        entry.update(metadata=meta,qc_status=status)
                        prod["|".join(meta[k] for k in ("DATA_PRODUCT_VERSION","DATA_PRODUCT_REVISION","SOFTWARE_VERSION","CALIBRATION_TABLES_NAMES"))]+=1
                        flags[str(meta["global_quality"])]+=1
                        if result is None:
                            cts[status]+=1
                        else:
                            g,s,c,a=result
                            q,centers,opts=p.holdouts(s,case)
                            v,n,solar=p.match_interval(r["start"],r["end"],ticks,x)
                            entry.update(stats=a,solar_status=solar,solar_ticks=n,mask_target_counts=[int(t.sum()) for t in q],
                                         mask_candidate_counts=opts)
                            paired=solar=="raw_complete";any_mask=bool(q.any());all_masks=bool(q.any(axis=(1,2)).all())
                            # No usable supervision: keep audit row, no NPZ.
                            if not any_mask:
                                cts["no_eligible_mask"]+=1
                            else:
                                prior=np.full((80,96),np.nan,np.float32)
                                ps="no_raw_omni" if not paired else "prior_unavailable"
                                if paired and models is not None:
                                    try:
                                        prior,details=get_prior(models,r,ticks,x);entry["prior_details"]=details;ps="generated"
                                    except Exception as e:
                                        prior[:]=np.nan;ps="prior_failed";entry["prior_error"]=type(e).__name__+": "+str(e)
                                entry["prior_status"]=ps
                                file=folder/(case+".npz");tmp=folder/(case+".tmp.npz")
                                np.savez_compressed(tmp,flux=g,observed=s,native_count=c,holdout=q,
                                    holdout_centers_h=centers,solar=v,prior=prior,mlat=p.LAT,mlt=p.MLT)
                                validate_saved(tmp,g,s,c,q,v,prior)
                                entry["source_sha256"]=p.sha(r["path"])
                                os.replace(tmp,file)
                                entry.update(npz=str(file.relative_to(out)),npz_sha256=p.sha(file))
                                cts["prepared"]+=1;cts["all_three_masks"]+=int(all_masks)
                                cts["raw_omni_paired"]+=int(paired)
                                cts["paired_all_three_masks"]+=int(paired and all_masks)
                                cts["prior_generated"]+=int(ps=="generated")
                                cts["prior_failed"]+=int(ps=="prior_failed")
                                cts["prior_all_three_masks"]+=int(ps=="generated" and all_masks)
                                for i,w in enumerate(p.WIDTHS):cts[f"mask_{w}h"]+=int(q[i].any())
                                for k,value in a.items():
                                    if k!="max_flux":support[k]+=value
                                max_flux=max(max_flux,a["max_flux"])
                                high_cases.append((a["max_flux"],case))
                                if len(row["examples"])<2:row["examples"].append({k:entry[k] for k in ("case","npz","npz_sha256","stats","solar_status","prior_status","mask_target_counts")})
                    except Exception as e:
                        entry["qc_status"]="processing_error";entry["error"]=type(e).__name__+": "+str(e);cts["processing_error"]+=1
                        if len(row["failure_examples"])<8:row["failure_examples"].append({"case":case,"error":entry["error"]})
                    mf.write(json.dumps(entry,allow_nan=False,ensure_ascii=False)+"\n")
                mf.flush()
                row.update(counts=dict(cts),products=dict(prod),global_flags=dict(flags),
                    support_stats=dict(support),max_flux=max_flux,highest_cases=sorted(high_cases,reverse=True)[:3])
                row["counts"]["excluded_or_failed"]=len(records)-cts["prepared"]
                report["counts"]={role:dict(sum((Counter(m["counts"]) for m in report["months"] if m["role"]==role),Counter())) for role in EXPECTED}
                p.write_json(summary,report)
                print(month,role,dict(cts),flush=True)
        report["manifest_sha256"]=p.sha(manifest)
        report["manifest_rows"]=sum(len(v) for v in groups.values())
        report["total_bytes"]=sum(f.stat().st_size for f in out.rglob("*.npz"))
        p.require(all(report["counts"][k].get("prepared",0)>0 for k in EXPECTED),"Empty development split")
        report["status"]="full_complete"
    except Exception as e:
        report["status"]="blocked";report["errors"].append(type(e).__name__+": "+str(e))
    finally:p.write_json(summary,report)
    print(json.dumps({k:report[k] for k in ("status","counts","prior_setup","errors")},indent=2))
    print("Return only:",summary)
    if report["status"]!="full_complete":raise SystemExit(2)

if __name__=="__main__":main()
