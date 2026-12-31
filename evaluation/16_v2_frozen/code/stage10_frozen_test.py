#!/usr/bin/env python3
# 冻结模型跨年测试
# 方法　沿用已核验的 2016 时间留出结果，评估 2008 历史留出扇区，按年份汇总。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage10_frozen_test.py

"""Frozen V2 evaluation: 2016 temporal holdout, 2008 historical holdout.
No model fitting, selection, calibration adjustment, OMNI, OVATION, or 2009 access.
Smoke uses development data only. Explicit --run-test completes 2008,
carrying forward the authenticated completed 2016 evaluation unchanged.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage10_frozen_test.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse, hashlib, json, shutil, sys, time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
import stage5b_prepare as p
import stage5b_full as qc
import stage6a_direct as b
import stage6a_expand_data as expand
import stage6a_train_expanded as exp
import stage9_diffusion as d
import stage9_calibrate as cal
import corpus_identity as identity

CAL_SHA="59ad1adfff0fadb7d2d375ff172ecf4b666f22431444f06cdf01a2d93cbac822"
FROZEN={"steps":10,"draws":64,"diffusion_calibration":[0.,1.,-.05],
        "iid_calibration":[0.,1.,.05],"point_lambda":1.}
YEARS=(2016,2008)
PER_MONTH=24
BLOCKED_SHA="fa317164c91df9502787b30439a2d300476853a21053ed1401e3fdb0046c1379"
V2_REPORT_SHA="9b31410fd55cdec898a2f1a475d57e4ffc72e153296741ffbb7401ba31cf399d"
V2_SCRIPT_SHA="3afddf6b0d532c926301792af25ac4e8c7abbe50c8abd475b644035b90af8deb"
EXPECTED_2016=[399,385,420,408,417,416,431,311,0,0,0,0]
EXPECTED_2016_QUALIFIED=[396,380,413,404,417,413,430,310,0,0,0,0]
PREP_BLOBS={
 "aurora_v2/scripts/stage5b_full.py":"f969b9892b5d3fcd551278e15423fbc3f4ec60e4",
 "aurora_v2/scripts/stage6a_expand_data.py":"e8e30986f0b928781c1e2f9df7c199aa1ba9bb3c",
 "paper_modif/Second_revision/Model_Diagnostic/stage5a_training_feasibility.py":"3e416c4ae40c9a739f108e2bab1e41f432a67398",
 "paper_modif/Second_revision/R2-1_R2-2_R2-3_R3-3_R3-4_R3-5/prepare_multievent_ssusi.py":"0f7b38b988c46f9dfc6b56ea281e5e3b4b154ccc",
 "paper_modif/Second_revision/R2-7_R3-10_R3-12_R3-13/prepare_center_aligned_ssusi.py":"88a4f0712e88a46cfacab4b784e944ce84a3dcf1"}

def git_blob(path):
    data=path.read_bytes()
    return hashlib.sha1(("blob %d\0"%len(data)).encode()+data).hexdigest()

def select_month(items,n=PER_MONTH,raw_count=None):
    # Skip only a month with no catalog acquisitions, not a QC failure.
    if raw_count==0:
        p.require(not items,"Inconsistent empty month")
        return []
    p.require(len(items)>=n,"Too few all-three-mask acquisitions in populated month")
    return [items[int((i+.5)*len(items)/n)] for i in range(n)]

def is_netcdf_hdf_error(exc):
    return isinstance(exc,OSError) and exc.errno==-101 and "NetCDF: HDF error" in str(exc)

def read_qc_retry(reader,r,gridder):
    """Retry only the specific NetCDF/HDF read error once; never relax QC."""
    try:
        return reader(r,gridder),None
    except OSError as exc:
        if not is_netcdf_hdf_error(exc):raise
        first=str(exc)
    try:
        return reader(r,gridder),{"status":"recovered","first_error":first}
    except OSError as exc:
        if not is_netcdf_hdf_error(exc):raise
        return None,{"status":"excluded","first_error":first,"retry_error":str(exc)}

def check_hdf_budget(n,processed):
    p.require(0<=n<=processed and 100*n<=processed,"Persistent HDF read exclusions exceed 1% of monthly candidates")

def prepare_year(root,year,report,dest,prior_inventory):
    p.require(year==2008,"Only unfinished 2008 may be prepared in this continuation")
    sys.path.insert(0,str(p.DIAG));sys.path.insert(0,str(p.BATCH));sys.path.insert(0,str(p.ROOT))
    from stage5a_training_feasibility import catalog
    from prepare_multievent_ssusi import case_name,native_to_centered
    records,cat=catalog(root,year)
    eligible=[r for r in records if r["start"].year==r["end"].year==year and r["start"].month==r["end"].month]
    clean,collisions=expand.partition(eligible,case_name)
    p.require(len({case_name(r) for r in clean})==len(clean) and len({str(r["path"].resolve()) for r in clean})==len(clean),"Catalog identity")
    raw_counts=Counter(r["start"].month for r in records)
    clean_counts=Counter(r["start"].month for r in clean)
    p.require(cat==prior_inventory["catalog"] and
              len(records)-len(eligible)==prior_inventory["month_boundary_excluded"] and
              len(collisions)==prior_inventory["identity_collision_rows"] and len(clean)==prior_inventory["eligible_unique"] and
              {f"{year}-{m:02d}":raw_counts[m] for m in range(1,13)}==prior_inventory["catalog_month_counts"] and
              all(raw_counts[m]>0 for m in range(1,13)),"2008 catalog differs from previous attempt")
    for m in prior_inventory["months"]:
        p.require(clean_counts[int(m["month"][-2:])]==m["counts"]["processed"],"Previously processed month candidate count differs")
    rec={"catalog":cat,"catalog_month_counts":{f"{year}-{m:02d}":raw_counts[m] for m in range(1,13)},"month_boundary_excluded":len(records)-len(eligible),
         "identity_collision_rows":len(collisions),"eligible_unique":len(clean),"months":[]}
    report["corpus"][str(year)]=rec
    selected=[];lineage=[]
    for m in range(1,13):
        month=f"{year}-{m:02d}";counts=Counter();products=Counter();stats=Counter();errors=Counter();examples=[]
        rows=sorted([r for r in clean if r["start"].month==m],key=lambda r:(r["start"],r["orbit"],str(r["path"])))
        candidates=[];maximum=0.;hdf_events=[]
        for r in rows:
            counts["processed"]+=1
            try:
                outcome,event=read_qc_retry(qc.read_qc,r,native_to_centered)
                if event is not None:
                    event.update(case=case_name(r),source_sha256=p.sha(r["path"]),source_name=r["path"].name)
                    hdf_events.append(event)
                    if event["status"]=="excluded":
                        counts["hdf_read_excluded"]+=1
                        continue
                    counts["hdf_read_recovered"]+=1
                result,meta,status=outcome
                products["|".join(meta[k] for k in ("DATA_PRODUCT_VERSION","DATA_PRODUCT_REVISION","DATA_DOCUMENTATION_VERSION","SOFTWARE_VERSION","CALIBRATION_TABLES_NAMES"))]+=1
                if result is None:counts[status]+=1;continue
                g,s,n,a=result
                q,centers,opts=p.holdouts(s,case_name(r))
                p.require(q.shape==(3,80,96) and not (q&~s[None]).any(),"Invalid target geometry")
                counts["prepared"]+=int(q.any())
                if not q.any():counts["no_eligible_mask"]+=1
                for j,w in enumerate(p.WIDTHS):counts[f"mask_{w}h"]+=int(q[j].any())
                if not q.any(axis=(1,2)).all():continue
                counts["all_three_masks"]+=1
                for key,value in a.items():
                    if key!="max_flux":stats[key]+=value
                maximum=max(maximum,a["max_flux"])
                info={"case":case_name(r),"month":month,"start":r["start"].isoformat()}
                candidates.append(((info,np.where(s,g,0).astype(np.float32),s,q,None),r,centers))
            except Exception as exc:
                msg=type(exc).__name__+": "+str(exc)
                counts["processing_error"]+=1;errors[msg]+=1
                if len(examples)<5:examples.append({"case":case_name(r),"error":msg})
        mr={"month":month,"counts":dict(counts),"products":dict(products),
            "all_three_support_stats":dict(stats),"max_flux":maximum,
            "failure_histogram":dict(errors),"failure_examples":examples,"hdf_read_events":hdf_events}
        rec["months"].append(mr);p.write_json(dest,report)
        # Product/schema exceptions are not silently accepted as sample exclusions.
        p.require(not errors,"Frozen QC processing errors in "+month)
        check_hdf_budget(counts["hdf_read_excluded"],len(rows))
        chosen=select_month(candidates,raw_count=raw_counts[m])
        mr["selection_status"]="selected" if chosen else "no_catalog_acquisitions"
        mr["catalog_acquisitions"]=raw_counts[m]
        for item,r,centers in chosen:
            selected.append(item)
            lineage.append({"case":item[0]["case"],"month":month,"start":r["start"].isoformat(),
                "end":r["end"].isoformat(),"source_sha256":p.sha(r["path"]),
                "target_pixels":[int(v.sum()) for v in item[3]],
                "centers_h":np.asarray(centers).tolist(),"support_pixels":int(item[2].sum())})
        mr["selected"]=len(chosen)
        p.write_json(dest,report);print("Test corpus",month,dict(counts),flush=True)
    populated=[m["month"] for m in rec["months"] if m["selected"]>0]
    missing=[m["month"] for m in rec["months"] if m["selected"]==0]
    expected=PER_MONTH*len(populated)
    p.require(expected>0 and len(selected)==len({x[0]["case"] for x in selected})==expected,"Test count")
    p.require(expected==288 and len(populated)==12,"2008 full-year test count")
    rec["evaluated_months"]=populated;rec["missing_catalog_months"]=missing
    rec["full_calendar_year"]=len(populated)==12
    rec["selection"]=lineage
    rec["counts"]=dict(sum((Counter(m["counts"]) for m in rec["months"]),Counter()))
    rec["selected_acquisitions"]=len(selected);rec["selected_sectors"]=3*len(selected)
    p.write_json(dest,report)
    return selected

def block_delta(rows,refs,kind,key,months):
    ref={(r["case"],r["width"]):r[kind][key] for r in refs}
    p.require(len(ref)==len(refs)==len(rows) and set(ref)=={(r["case"],r["width"]) for r in rows},"Paired targets differ")
    cases=defaultdict(list)
    for r in rows:
        v=r[kind][key];w=ref[(r["case"],r["width"])]
        if v is not None and w is not None:cases[r["case"]].append(v-w)
    blocks=defaultdict(list)
    for case,v in cases.items():blocks[months[case]].append(float(np.mean(v)))
    if not blocks:return None
    a=np.asarray([np.mean(v) for v in blocks.values()])
    rng=np.random.default_rng(d.SEED)
    ci=np.quantile(a[rng.integers(0,len(a),(5000,len(a)))].mean(1),[.025,.975])
    return {"month_means":{k:float(np.mean(v)) for k,v in blocks.items()},
        "equal_month_mean":float(a.mean()),"descriptive_month_bootstrap_95pct":ci.tolist(),
        "months":len(a),"note":"Calendar-month block sensitivity over actually evaluated months; few blocks, not storm-independent inference."}

def evaluate_year(model,base,items,device,a,scale,smoke,out,year):
    rows=defaultdict(list);start=time.perf_counter()
    months={v[0]["case"]:v[0]["month"] for v in items}
    lookup={v[0]["case"]:v for v in items}
    plain=b.baselines(items)
    simple={name:{(r["case"],r["width"]):r for r in rr} for name,rr in plain.items()}
    s,m=(4,4) if smoke else (FROZEN["steps"],FROZEN["draws"])
    raw_s,raw_m=(2,2) if smoke else (20,16)
    # Fixed illustrative cases (first selected case each month, width 4h).
    examples={next(v[0]["case"] for v in items if v[0]["month"]==month) for month in sorted(set(months.values()))}
    folder=out/str(year);folder.mkdir()
    with (folder/"per_sector.jsonl").open("w",encoding="utf-8") as stream:
        for case,w,g,q,c1,z,raw,iid in cal.generate(model,base,items,device,a,scale,s,m,raw_s,raw_m,True):
            calibrated=cal.transform(z,c1,q,FROZEN["diffusion_calibration"])
            iidcal=cal.transform(iid,c1,q,FROZEN["iid_calibration"])
            for name,e in (("raw_stage9",raw),("diffusion",z),("diffusion_calibrated",calibrated),
                           ("iid",iid),("iid_calibrated",iidcal),("C1",np.stack([c1,c1]))):
                r=cal.row(case,w,e.mean(0),g,q,e,True)
                if name in ("raw_stage9","diffusion","diffusion_calibrated"):r["member_point"]=cal.mean_members(e,g,q)
                rows[name].append(r)
            for name,rr in simple.items():
                point={k:v for k,v in rr[(case,w)].items() if k not in ("case","width")}
                rows[name].append(dict(case=case,width=w,point=point,prob=None))
            for name,rr in rows.items():stream.write(json.dumps(dict(method=name,**rr[-1]),allow_nan=False)+"\n")
            if case in examples and w==2:
                item=lookup[case];known=item[2]&~q
                def overlay(pred):
                    v=np.where(known,g,np.where(q,pred,np.nan))
                    p.require(np.array_equal(v[known],g[known]) and np.isnan(v[~(known|q)]).all(),"Overlay invalid")
                    return v.astype(np.float32)
                lo,hi=np.quantile(calibrated,[.1,.9],axis=0)
                np.savez_compressed(folder/(case+".npz"),truth=np.where(item[2],g,np.nan),known=known,query=q,
                    c1=overlay(c1),point=overlay(z.mean(0)),prob_mean=overlay(calibrated.mean(0)),
                    lower80=overlay(lo),upper80=overlay(hi),members=np.stack([overlay(v) for v in calibrated[:4]]),
                    mlat=p.LAT,mlt=p.MLT)
    p.require(all(len(v)==3*len(items) for v in rows.values()),"Test sector count")
    result={"metrics":{k:cal.summary(v) for k,v in rows.items()},"contrasts":{},
            "point_product":"diffusion","probability_product":"diffusion_calibrated",
            "steps":s,"draws":m,"seconds":time.perf_counter()-start,"illustrative_cases":sorted(examples)}
    for name,ref,kind,key in (
        ("diffusion","C1","point","rmse"),("diffusion","periodic_interpolation","point","rmse"),
        ("diffusion_calibrated","C1","point","rmse"),
        ("diffusion","iid","prob","crps"),("diffusion_calibrated","iid_calibrated","prob","crps"),
        ("diffusion_calibrated","C1","prob","crps"),("diffusion_calibrated","diffusion","prob","crps")):
        rec=cal.paired_delta(rows[name],rows[ref],key,kind)
        result["contrasts"][name+"_vs_"+ref+"_"+key]={"acquisition":rec,"month":block_delta(rows[name],rows[ref],kind,key,months)}
    return result

def inherit_2016(previous,source,out,report):
    """Verify recorded metrics from old per-sector rows, copy existing artifacts.
    This does not re-read 2016 EDR or perform inference or select new examples.
    """
    corpus=previous["corpus"]["2016"];result=previous["results"]["2016"]
    p.require(corpus["selected_acquisitions"]==192 and corpus["selected_sectors"]==576 and
              corpus["evaluated_months"]==[f"2016-{m:02d}" for m in range(1,9)] and
              corpus["full_calendar_year"] is False and result["steps"]==10 and result["draws"]==64 and
              result["point_product"]=="diffusion" and result["probability_product"]=="diffusion_calibrated","2016 result metadata")
    cases={v["case"] for v in corpus["selection"]}
    targets={(case,w) for case in cases for w in range(3)}
    p.require(len(cases)==192,"2016 case count")
    folder=source.parent/"2016";rows=defaultdict(list)
    with (folder/"per_sector.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rr=json.loads(line);name=rr.pop("method");rows[name].append(rr)
    p.require(set(rows)==set(result["metrics"]),"2016 methods differ")
    for name,rr in rows.items():
        p.require(len(rr)==576 and {(v["case"],v["width"]) for v in rr}==targets,"2016 sector identity differs")
        p.require(cal.summary(rr)==result["metrics"][name],"2016 aggregate differs: "+name)
    examples=result["illustrative_cases"]
    p.require(len(examples)==len(set(examples))==8 and set(examples)<=cases,"2016 illustrative case identity")
    target=out/"2016";target.mkdir()
    hashes={}
    for name in ["per_sector.jsonl"]+[case+".npz" for case in examples]:
        p.require(Path(name).name==name,"Invalid artifact name")
        src=folder/name;dst=target/name
        p.require(src.is_file(),"Missing completed 2016 artifact: "+name)
        sha=p.sha(src);shutil.copy2(src,dst)
        p.require(p.sha(dst)==sha,"2016 artifact copy differs")
        hashes[name]=sha
    report["corpus"]["2016"]=corpus
    report["results"]["2016"]=result
    report["inherited_2016"]={"source_report_sha256":V2_REPORT_SHA,"source_script_sha256":V2_SCRIPT_SHA,
        "aggregate_recomputed_from_per_sector":True,"artifact_sha256":hashes,"inference_repeated":False}

def self_test():
    cal.self_test();qc.self_test()
    assert select_month(list(range(48)))==list(range(1,48,2))
    assert select_month([],raw_count=0)==[]
    try:select_month([],raw_count=10)
    except ValueError:pass
    else:raise AssertionError("Populated month with failed QC was silently omitted")
    assert sum(EXPECTED_2016)==3187 and sum(EXPECTED_2016_QUALIFIED)==3163
    assert YEARS==(2016,2008) and 2009 not in YEARS
    assert is_netcdf_hdf_error(OSError(-101,"NetCDF: HDF error"))
    assert not is_netcdf_hdf_error(OSError(-101,"other")) and not is_netcdf_hdf_error(OSError(5,"NetCDF: HDF error"))
    def reader(r,gridder):raise OSError(-101,"NetCDF: HDF error")
    outcome,event=read_qc_retry(reader,None,None)
    assert outcome is None and event["status"]=="excluded"
    seen=[]
    def recovered(r,gridder):
        seen.append(1)
        if len(seen)==1:raise OSError(-101,"NetCDF: HDF error")
        return ("ok",{}, "pass")
    outcome,event=read_qc_retry(recovered,None,None)
    assert outcome[0]=="ok" and event["status"]=="recovered" and len(seen)==2
    def other(r,gridder):raise ValueError("schema")
    try:read_qc_retry(other,None,None)
    except ValueError:pass
    else:raise AssertionError("Unexpected QC error was suppressed")
    check_hdf_budget(1,395)
    try:check_hdf_budget(4,395)
    except ValueError:pass
    else:raise AssertionError("HDF exclusion budget not enforced")
    for rel,sha in PREP_BLOBS.items():assert git_blob(p.ROOT/rel)==sha
    print("Stage10 CPU selection, frozen source and upstream tests PASS")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    modes=ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--self-test",action="store_true");modes.add_argument("--smoke",action="store_true");modes.add_argument("--run-test",action="store_true")
    ap.add_argument("--device",default="npu:0");ap.add_argument("--edr-root",type=Path,default=p.EDR)
    ap.add_argument("--data-root",type=Path,default=p.OUT/"5b_full_qc")
    ap.add_argument("--expanded-root",type=Path,default=p.OUT/"6a_expanded_corpus")
    ap.add_argument("--stage7-result",type=Path,default=p.OUT/"stage7_loss_train/stage7_loss_summary.json")
    ap.add_argument("--stage9-result",type=Path,default=p.OUT/"stage9_diffusion_train/stage9_diffusion_summary.json")
    ap.add_argument("--cal-result",type=Path,default=p.OUT/"stage9_calibrate/stage9_calibrate_summary.json")
    ap.add_argument("--blocked-result",type=Path,default=p.OUT/"stage10_frozen_test/stage10_summary.json")
    ap.add_argument("--v2-result",type=Path,default=p.OUT/"stage10_frozen_test_v2/stage10_summary.json")
    ap.add_argument("--output-root",type=Path)
    args=ap.parse_args()
    if args.self_test:self_test();return
    out=(args.output_root or p.OUT/("stage10_smoke_v3" if args.smoke else "stage10_frozen_test_v3")).resolve()
    roots=[p.ROOT,args.edr_root.resolve(),args.data_root.resolve(),args.expanded_root.resolve(),
           args.stage7_result.parent.resolve(),args.stage9_result.parent.resolve(),args.cal_result.parent.resolve(),args.blocked_result.parent.resolve(),args.v2_result.parent.resolve()]
    p.require(all(out!=r and r not in out.parents and out not in r.parents for r in roots),"Independent output required")
    out.mkdir(parents=True,exist_ok=False);dest=out/"stage10_summary.json"
    report={"stage":"10","status":"running","errors":[],"smoke":args.smoke,"training_performed":False,"calibration_refit":False,
        "script_sha256":p.sha(Path(__file__)),"calibration_report_sha256":CAL_SHA,"frozen":FROZEN,
        "reserved_years_opened":[],"opened_in_this_run":[],"previous_attempt_opened":[2016,2008],"previous_blocked_report_sha256":V2_REPORT_SHA,"original_blocked_report_sha256":BLOCKED_SHA,"reserve_2009_opened":False,"corpus":{},"results":{},
        "policy":{"year_order":list(YEARS),"continuation":"inherit authenticated 2016 results; evaluate only 2008",
                  "hdf_read_policy":"retry exact NetCDF HDF errno -101 once; if persistent exclude whole acquisition with source SHA, max 1% of processed candidates per month; all other errors block","2016":"later temporal holdout, available January-August only","2008":"historical unseen-year holdout",
                  "selection":"all original QC, quarantine case-name collisions, same-month acquisitions, all three geometric masks, 24 per populated catalog month time ordinal; skip only absent catalog months; retain strict QC and quota",
                  "scope":"observed-support 1/2/4h artificial queries only; no global map validation",
                  "point":"raw diffusion ensemble mean","probability":"fixed transformed diffusion; raw and calibrated controls retained",
                  "no_selection_on_test":True,"primary_comparisons":["point RMSE vs C1 and interpolation","calibrated empirical CRPS vs calibrated iid and C1"],
                  "interpretation":"report each year separately; descriptive acquisition and month block intervals; no re-tuning on heldout years"}}
    try:
        p.require(p.sha(args.blocked_result)==BLOCKED_SHA,"Original blocked report fingerprint differs")
        previous=json.loads(args.blocked_result.read_text())
        p.require(previous["status"]=="blocked" and previous["reserved_years_opened"]==[2016] and not previous["results"]
                  and previous["frozen"]==FROZEN and previous["training_performed"] is False and previous["calibration_refit"] is False
                  and previous["errors"]==["ValueError: Too few all-three-mask acquisitions in month"],"Previous attempt gate")
        p.require(p.sha(args.v2_result)==V2_REPORT_SHA,"Second blocked report fingerprint differs")
        v2=json.loads(args.v2_result.read_text())
        p.require(v2["status"]=="blocked" and v2["script_sha256"]==V2_SCRIPT_SHA and
                  v2["errors"]==["ValueError: Frozen QC processing errors in 2008-09"] and
                  v2["reserved_years_opened"]==[2016,2008] and v2["reserve_2009_opened"] is False and
                  v2["previous_blocked_report_sha256"]==BLOCKED_SHA and set(v2["results"])=={"2016"} and
                  v2["frozen"]==FROZEN and v2["calibration_report_sha256"]==CAL_SHA and
                  v2["checkpoint_sha256"]==cal.BEST_SHA and v2["base_checkpoint_sha256"]==d.BASE_CKPT and
                  v2["qc_source_blobs"]==PREP_BLOBS and not v2["smoke"] and
                  v2["training_performed"] is False and v2["calibration_refit"] is False,"Second attempt gate")
        ckpt=args.stage9_result.parent/"best.pth";base_ckpt=args.stage7_result.parent/"C1/best_structure.pth"
        p.require(p.sha(args.cal_result)==CAL_SHA and p.sha(args.stage9_result)==cal.REPORT_SHA and
                  p.sha(ckpt)==cal.BEST_SHA and p.sha(args.stage7_result)==d.S7_SHA and p.sha(base_ckpt)==d.BASE_CKPT,"Frozen fingerprints differ")
        review=json.loads(args.cal_result.read_text());src=json.loads(args.stage9_result.read_text())
        p.require(review["status"]=="sampling_calibration_complete" and not review["errors"] and
            review["reserved_years_opened"] is False and review["selected_config"]==FROZEN and not review["smoke"],"Calibration gate")
        p.require(src["status"]=="diffusion_training_complete" and src["reserved_years_opened"] is False and not src["errors"],"Training gate")
        p.require(p.sha(Path(cal.__file__))==review["script_sha256"] and p.sha(Path(d.__file__))==src["config"]["script_sha256"],"Inference source differs")
        for mod in (p,b,exp,identity):p.require(p.sha(Path(mod.__file__))==src["config"]["helpers"][mod.__name__],"Frozen helper differs")
        for rel,sha in PREP_BLOBS.items():p.require(git_blob(p.ROOT/rel)==sha,"Frozen QC source differs: "+rel)
        report["qc_source_blobs"]=PREP_BLOBS
        report["checkpoint_sha256"]=cal.BEST_SHA;report["base_checkpoint_sha256"]=d.BASE_CKPT
        torch.set_num_threads(4)
        if args.device.startswith("npu"):
            import torch_npu
            torch.npu.set_device(args.device)
        elif args.device.startswith("cuda"):torch.cuda.set_device(args.device)
        device=torch.device(args.device)
        state=torch.load(ckpt,map_location="cpu",weights_only=True)
        scale=state["residual_scale"]
        p.require(scale==src["calibration"]["scale"]==review["residual_scale"] and state["base_checkpoint_sha256"]==d.BASE_CKPT
            and torch.equal(state["alpha_bar"],d.schedule()) and state["index"]==30,"Checkpoint metadata differs")
        model=d.Denoiser().to(device);model.load_state_dict(state["model"],strict=True);model.eval().requires_grad_(False)
        base=b.UNet().to(device);base.load_state_dict(torch.load(base_ckpt,map_location="cpu",weights_only=True)["model"],strict=True);base.eval().requires_grad_(False)
        a=state["alpha_bar"].to(device)
        report["residual_scale"]=scale
        p.write_json(dest,report)
        if args.smoke:
            items,_=cal.load_validation(args,report,src)
            for y,v in items.items():
                report["results"][y]=evaluate_year(model,base,v,device,a,scale,True,out,y);p.write_json(dest,report)
        else:
            report["reserved_years_opened"]=[2016,2008]
            inherit_2016(v2,args.v2_result,out,report)
            p.write_json(dest,report)
            report["opened_in_this_run"].append(2008);p.write_json(dest,report)
            items=prepare_year(args.edr_root,2008,report,dest,v2["corpus"]["2008"])
            report["results"]["2008"]=evaluate_year(model,base,items,device,a,scale,False,out,2008)
            p.write_json(dest,report)
        report["status"]="smoke_complete" if args.smoke else "frozen_test_complete"
    except Exception as exc:
        import traceback
        report["status"]="blocked";report["errors"].append(type(exc).__name__+": "+str(exc));report["traceback"]=traceback.format_exc()
    finally:p.write_json(dest,report)
    print("Return only:",dest,report["status"],flush=True)
    if report["status"]=="blocked":raise SystemExit(2)

if __name__=="__main__":main()
