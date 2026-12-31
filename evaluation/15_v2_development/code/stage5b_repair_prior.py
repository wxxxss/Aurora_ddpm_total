#!/usr/bin/env python3
# 缺失先验恢复核验
# 方法　仅重建失败的事件先验，核对周期 MLT 网格与冻结样本身份。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage5b_repair_prior.py

"""Recover only failed V2 event priors; preserve the completed QC corpus.

The upstream interp_wedge mutates individual MLT rows in place to -12..12.
Validate the row-wise periodic equivalence to the declared source grid.
Never patch the upstream OVATION module or reuse unverified V1 arrays.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage5b_repair_prior.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import json
import os
import sys
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np
import stage5b_prepare as p
import stage5b_full as old
import corpus_identity as identity

DATA_SHA="fd53b43fbbac46df0ac206d6eb04d1e63e9908f2c471a4faa1f52a3ae50133f0"
MANIFEST_SHA="46f290887f2af957c46a1755fe8e8c3b023e0a665686c1dc348202df5426278e"
EXPECTED={"train":3140,"validation":3382}
COEFF_SHA="0a4e913e6bb375a0a49babbc2d322f114f7d045174aebd401a8cc3ec0e01cc7a"
OVATION_SHA="dd9e63af4b4056d8960f12ec1de55b15e60e3f89bf5f1109831d183b898aaa43"

def regrid_rows(lat,mlt,flux):
    lat=np.asarray(lat,float);mlt=np.asarray(mlt,float);f=np.asarray(flux,float)
    p.require(lat.shape==mlt.shape==f.shape==(80,96),"Unexpected prior grid shape")
    p.require(np.allclose(lat,p.LAT[:,None],atol=1e-5),"Unexpected MLAT")
    p.require(np.isfinite(mlt).all() and np.isfinite(f).all(),"Nonfinite prior or coordinates")
    # Only accept the exact declared column order modulo 24.
    # A row may have wrapped its coordinates but its flux column order is unchanged.
    xx=np.linspace(0.,24.,96)
    delta=(mlt-xx[None,:]+12)%24-12
    if not np.allclose(delta,0,atol=1e-5):
        xx=p.MLT.copy();delta=(mlt-xx[None,:]+12)%24-12
        p.require(np.allclose(delta,0,atol=1e-5),"MLT not periodically equivalent to supported declared grids")
    seam=None
    if np.isclose(xx[-1],24):
        seam=float(np.max(np.abs(f[:,0]-f[:,-1])))
        f=f.copy();f[:,0]=(f[:,0]+f[:,-1])/2;f=f[:,:-1];xx=xx[:-1]
    g=np.stack([np.interp(p.MLT,xx,row,period=24) for row in f])
    return np.maximum(g,0).astype(np.float32),seam,int((g<0).sum())

def self_test():
    identity.self_test()
    la,lt=np.meshgrid(p.LAT,np.linspace(0,24,96),indexing="ij")
    f=np.cos(lt*np.pi/12)+2
    reference=old.regrid(la,lt,f)[0]
    changed=lt.copy();changed[:50]=np.where(changed[:50]>12,changed[:50]-24,changed[:50])
    assert np.array_equal(regrid_rows(la,changed,f)[0],reference)
    try:old.regrid(la,changed,f)
    except ValueError:pass
    else:raise AssertionError("Expected old rejection")
    bad=changed.copy();bad[0,2]+=1
    try:regrid_rows(la,bad,f)
    except ValueError:pass
    else:raise AssertionError("Unexpected coordinates accepted")
    print("5b prior row-wise periodic coordinate test PASS")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--data-root",type=Path,default=p.OUT/"5b_full_qc")
    ap.add_argument("--output-root",type=Path,default=p.OUT/"5b_prior_repair_v2")
    args=ap.parse_args()
    if args.self_test:self_test();return
    root=args.data_root.resolve();out=args.output_root.resolve()
    p.require(p.ROOT not in out.parents and out!=p.ROOT and not out.exists() and root not in out.parents,"Use new independent output")
    out.mkdir(parents=True)
    report={"stage":"5b.2_prior_repair","status":"running","script_sha256":p.sha(Path(__file__)),
        "corpus_summary_sha256":DATA_SHA,"manifest_sha256":MANIFEST_SHA,"reserved_years_opened":False,
        "prior_policy":old.PRIOR_POLICY+"_rowwise_periodic_coordinates","counts":{},"months":[],
        "errors":[],"probes":[]}
    dest=out/"prior_repair_summary.json"
    try:
        rows=identity.load_checked_rows(root,report)
        report["manifest_guard_sha256"]=p.sha(Path(identity.__file__))
        pairs=[r for r in rows if r.get("npz") and r.get("solar_status")=="raw_complete"]
        expected=dict(Counter(r["role"] for r in pairs))
        p.require(expected==report["manifest_identity"]["retained_paired"],"Retained paired count")
        p.write_json(dest,report)
        for r in pairs:
            role=r["role"];rel=Path(r["npz"])
            p.require((role=="train" and "2006-02"<=r["month"]<="2006-12") or
                      (role=="validation" and "2007-01"<=r["month"]<="2007-12"),"Forbidden data split")
            p.require(not rel.is_absolute() and len(rel.parts)==3 and rel.parts[:2]==(role,r["month"])
                      and rel.name==r["case"]+".npz" and (root/rel).resolve().is_relative_to(root),"Bad sample path")
        report["original_failure_histogram"]=dict(Counter(r.get("prior_error","unrecorded") for r in pairs))
        sys.path.insert(0,str(p.ROOT))
        from auroramaps import ovation as ao
        p.require(p.sha(old.PREMODEL)==COEFF_SHA and p.sha(Path(ao.__file__))==OVATION_SHA,"Prior coefficient or implementation changed")
        report["coefficient_sha256"]=COEFF_SHA;report["implementation_sha256"]=OVATION_SHA
        models=(ao.FluxEstimator("diff","electron energy flux"),ao.FluxEstimator("mono","electron energy flux"))
        # Override only the V2 helper, in this process; no source file changes.
        old.regrid=regrid_rows
        cache={}
        def generate(r):
            key=(r["role"],r["month"])
            if key not in cache:
                folder=root/key[0]/key[1]
                with np.load(folder/"omni_raw.npz",allow_pickle=False) as z:
                    ticks=z["utc_seconds"];x=z["values"]
                y,m=map(int,key[1].split("-"))
                p.require(np.array_equal(ticks,p.month_ticks(y,m)) and x.shape==(len(ticks),5),"OMNI grid mismatch")
                cache[key]=(ticks,x)
            ticks,x=cache[key]
            a=datetime.fromisoformat(r["start"]);b=datetime.fromisoformat(r["end"])
            v,n,status=p.match_interval(a,b,ticks,x)
            p.require(status=="raw_complete" and n==r["solar_ticks"],"OMNI match changed")
            file=root/r["npz"]
            p.require(p.sha(file)==r["npz_sha256"],"Source NPZ hash changed")
            with np.load(file,allow_pickle=False) as z:
                p.require(np.array_equal(z["solar"],v),"Saved solar differs from raw pairing")
            g,detail=old.get_prior(models,{"start":a,"end":b,"midpoint":a+(b-a)/2},ticks,x)
            return g,detail
        # Probe six spread acquisitions before spending compute on all pairs.
        for role in EXPECTED:
            subset=[r for r in pairs if r["role"]==role]
            for i in (0,len(subset)//2,len(subset)-1):
                r=subset[i]
                try:
                    g,detail=generate(r)
                    report["probes"].append(dict(case=r["case"],status="pass",**detail))
                except Exception as e:
                    report["probes"].append(dict(case=r["case"],status="fail",error=type(e).__name__+": "+str(e),traceback=traceback.format_exc()))
        p.require(all(r["status"]=="pass" for r in report["probes"]),"Prior probe failed; see traceback, do not repeat full generation")
        with (out/"prior_manifest.jsonl").open("w",encoding="utf-8") as mf:
            for key in sorted({(r["role"],r["month"]) for r in pairs}):
                folder=out/key[0]/key[1];folder.mkdir(parents=True)
                selected=[r for r in pairs if (r["role"],r["month"])==key]
                counts=Counter();fail=[];seams=[]
                for r in selected:
                    entry={"case":r["case"],"role":key[0],"month":key[1],"source_npz_sha256":r["npz_sha256"]}
                    try:
                        g,detail=generate(r)
                        file=folder/(r["case"]+"_prior.npz");tmp=folder/(r["case"]+"_tmp.npz")
                        np.savez_compressed(tmp,prior=g,mlat=p.LAT,mlt=p.MLT)
                        with np.load(tmp,allow_pickle=False) as check:
                            p.require(np.array_equal(check["prior"],g),"Prior roundtrip")
                        os.replace(tmp,file)
                        entry.update(status="generated",npz=str(file.relative_to(out)),sha256=p.sha(file),detail=detail)
                        counts["generated"]+=1
                        if detail["seam_max_abs_before_merge"] is not None:seams.append(detail["seam_max_abs_before_merge"])
                    except Exception as e:
                        entry.update(status="failed",error=type(e).__name__+": "+str(e));counts["failed"]+=1
                        if len(fail)<5:fail.append(entry.copy())
                    mf.write(json.dumps(entry,allow_nan=False)+"\n")
                mf.flush()
                report["months"].append(dict(role=key[0],month=key[1],paired=len(selected),counts=dict(counts),
                                             failure_examples=fail,max_seam_before_merge=max(seams) if seams else None))
                report["counts"]={role:dict(sum((Counter(m["counts"]) for m in report["months"] if m["role"]==role),Counter())) for role in EXPECTED}
                p.write_json(dest,report)
                print(key,dict(counts),flush=True)
        report["prior_manifest_sha256"]=p.sha(out/"prior_manifest.jsonl")
        report["status"]="prior_complete" if all(report["counts"][k].get("generated",0)==n for k,n in expected.items()) else "prior_partial"
    except Exception as e:
        report["status"]="blocked";report["errors"].append(type(e).__name__+": "+str(e));report["traceback"]=traceback.format_exc()
    finally:p.write_json(dest,report)
    print("Prior status:",report["status"],dest)
    if report["status"]=="blocked":raise SystemExit(2)

if __name__=="__main__":main()
