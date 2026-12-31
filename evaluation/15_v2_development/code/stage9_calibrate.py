#!/usr/bin/env python3
# 扩散步数、校准与点估计融合
# 方法　在开发集分开选择和检查采样参数，比较多样本汇总和融合结果。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage9_calibrate.py

"""9.3: frozen diffusion sampling sensitivity, development calibration and point fusion.
Tune on the prior 48/year checkpoint-selection cases; assess remaining 240/year.
Both are development cohorts, NOT independent test data. No training or test-year I/O.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage9_calibrate.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse, itertools, json, math, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import stage9_diffusion as d
import stage5b_prepare as p
import stage6a_direct as b
import stage6a_train_expanded as exp
import corpus_identity as identity

REPORT_SHA="9845861898e2720eb13d62c9619209884b28193e6e2c3ae48d64bbf4b9fcb6dd"
BEST_SHA="97c003f0af56f3b26c439d4c36e1a432e9519f532ce1bb04a1bf695184a6722b"
STEPS=(10,20,50,100)
DRAWS=(8,16,32,64)
GRID=tuple(itertools.product((0.,.5,1.),(.75,1.,1.25,1.5),(-.05,0.,.05)))
IDENTITY=(1.,1.,0.)
BLENDS=(0.,.25,.5,.75,1.)
GUARD=.01

def transform(z,c1,q,params):
    # Physical input/output; location and dispersion correction in log space.
    # Never fit parameters to a test label at inference.
    if tuple(params)==IDENTITY:return z
    mix,spread,shift=params
    logs=np.log1p(z[:,q]);center=logs.mean(0)
    new=(1-mix)*np.log1p(c1[q])+mix*center+shift+spread*(logs-center)
    out=np.zeros_like(z)
    out[:,q]=np.expm1(np.maximum(0,new))
    p.require(np.isfinite(out).all(),"Nonfinite calibrated ensemble")
    return out

def quick(z,y):
    m=len(z);a=np.abs(z-y).mean(0)
    pair=np.sum(np.sort(z,axis=0)*(2*np.arange(1,m+1)-m-1)[:,None],axis=0)
    lo,hi=np.quantile(z,[.1,.9],axis=0)
    return float((a-pair/m**2).mean()),float(((y>=lo)&(y<=hi)).mean())

def diagnostics(z,y,q,case,w):
    z=z[:,q];y=y[q];m=len(z)
    out={}
    for cutoff,name in ((0.,"zero"),(.01,"nearzero"),(1.,"strong")):
        event=(z>=cutoff) if name=="strong" else (z<=cutoff)
        obs=(y>=cutoff) if name=="strong" else (y<=cutoff)
        prob=event.mean(0)
        out["brier_"+name]=float(((prob-obs)**2).mean())
        out["prob_"+name]=float(prob.mean());out["observed_"+name]=float(obs.mean())
        # Sector-normalized reliability components, aggregate by acquisition.
        bins=np.minimum(9,np.floor(10*prob).astype(int))
        for i in range(10):
            mask=bins==i
            out[f"rel_{name}_{i}_mass"]=float(mask.mean())
            out[f"rel_{name}_{i}_p"]=float(np.where(mask,prob,0).mean())
            out[f"rel_{name}_{i}_y"]=float(np.where(mask,obs,0).mean())
    for nominal in (50,80,90,95):
        tail=(1-nominal/100)/2
        lo,hi=np.quantile(z,[tail,1-tail],axis=0)
        out[f"coverage{nominal}"]=float(((y>=lo)&(y<=hi)).mean())
        out[f"width{nominal}"]=float((hi-lo).mean())
        if nominal==80:
            out["lower_miss80"]=float((y<lo).mean());out["upper_miss80"]=float((y>hi).mean())
            out["lower80_exact_zero"]=float((lo==0).mean())
    # Non-interpolated outward order statistics: diagnostic only.
    ordered=np.sort(z,axis=0)
    lo=ordered[math.floor(.1*(m-1))];hi=ordered[math.ceil(.9*(m-1))]
    out["coverage80_outward_order"]=float(((y>=lo)&(y<=hi)).mean())
    out["width80_outward_order"]=float((hi-lo).mean())
    # Randomized verification rank, uniform under exchangeability including ties.
    # Do not call this a continuous PIT computed from an exact CDF.
    rng=np.random.default_rng(d.stable_seed(d.SEED,"rank",case,w))
    lower=(z<y).sum(0);upper=(z<=y).sum(0)
    rank=(lower+rng.random(len(y))*(upper-lower+1))/(m+1)
    h=np.histogram(rank,bins=np.linspace(0,1,11))[0]/len(y)
    out.update({f"rank_bin_{i}":float(v) for i,v in enumerate(h)})
    return out

def summary(rows):
    point=b.aggregate([dict(case=r["case"],width=r["width"],**r["point"]) for r in rows])
    prob=[dict(case=r["case"],width=r["width"],**r["prob"]) for r in rows if r.get("prob") is not None]
    members=[dict(case=r["case"],width=r["width"],**r["member_point"]) for r in rows if "member_point" in r]
    return {"point":point,"probability":d.probabilistic_aggregate(prob) if prob else None,
            "mean_member_metrics":b.aggregate(members) if members else None}

def probability(z,y,q,case,w,extra=False):
    out=d.probability_metrics(z,y,q)
    if extra:out.update(diagnostics(z,y,q,case,w))
    return out

def row(case,w,point,y,q,ensemble=None,extra=False):
    return dict(case=case,width=w,point=b.metrics(point,y,q),
                prob=None if ensemble is None else probability(ensemble,y,q,case,w,extra))

def mean_members(ensemble,y,q):
    rr=[b.metrics(v,y,q) for v in ensemble]
    keys=("rmse","mae","bias","peak_abs_error","peak_ratio","strong_rmse","edge_mae","edge_ratio")
    return {k:float(np.mean([r[k] for r in rr if r[k] is not None])) if any(r[k] is not None for r in rr) else None for k in keys}

def paired_delta(a,c,key,kind):
    ref={(r["case"],r["width"]):r[kind][key] for r in c}
    p.require(len(ref)==len(c)==len(a) and set(ref)=={(r["case"],r["width"]) for r in a},"Contrast targets differ")
    groups=defaultdict(list)
    for r in a:
        v=r[kind][key];z=ref[(r["case"],r["width"])]
        if v is not None and z is not None:groups[r["case"]].append(v-z)
    delta=np.asarray([np.mean(v) for v in groups.values()])
    if len(delta)==0:return None
    rng=np.random.default_rng(d.SEED)
    ci=np.quantile(delta[rng.integers(0,len(delta),(5000,len(delta)))].mean(1),[.025,.975])
    return {"metric":key,"mean_difference":float(delta.mean()),"acquisitions":len(delta),
            "wins":int((delta<0).sum()),"descriptive_bootstrap_95pct":ci.tolist()}

def load_validation(args,report,review):
    _,old=b.load_manifest(args.data_root,report);new=exp.load_expanded(args.expanded_root)
    refs={"2007":[(args.data_root,r) for r in old["validation"]],
          "2015":[(args.expanded_root,r) for r in new if r["role"]=="validation"]}
    all_items={};tune={}
    for y,v in refs.items():
        index={r["case"]:(root,r) for root,r in v}
        ids=review["final_case_ids"][y];small=review["selection_case_ids"][y]
        p.require(len(ids)==len(set(ids))==288 and len(small)==len(set(small))==48 and set(small)<=set(ids),"Frozen validation IDs")
        if args.smoke:
            small=small[:2];ids=small+[k for k in ids if k not in review["selection_case_ids"][y]][:2]
        all_items[y]=[exp.compact(*index[k],False) for k in ids]
        lookup={a[0]["case"]:a for a in all_items[y]}
        tune[y]=[lookup[k] for k in small]
        p.require(all(a[3].any(axis=(1,2)).all() for a in all_items[y]),"Missing fixed width")
    report["cohorts"]={y:{"tune":[a[0]["case"] for a in tune[y]],
        "remaining":[a[0]["case"] for a in all_items[y] if a[0]["case"] not in {v[0]["case"] for v in tune[y]}]} for y in refs}
    return all_items,tune

@torch.no_grad()
def generate(model,base,items,device,a,scale,steps,draws,raw_steps=None,raw_draws=None,need_iid=False):
    # All draw counts/steps share case-width-draw seeds. Original batch order
    # retained on full-cohort reproduction. No true target is fed to networks.
    model.eval();base.eval()
    for batch,(x,y,q,cases,width) in enumerate(exp.loader(items)):
        x=x.to(device);qt=q.to(device).bool();mu=base(x)
        c1=np.expm1(mu.cpu().numpy().astype(np.float64))
        ens=[];raw=[];iid=[]
        for j in range(draws):
            noise=d.fixed_noise(cases,width,j,tuple(q.shape[1:])).to(device)
            z=d.sample(model,x,mu,qt,noise,a,scale,steps)
            ens.append(z.cpu().numpy())
            if raw_steps is not None and j<raw_draws:
                r=z if steps==raw_steps else d.sample(model,x,mu,qt,noise,a,scale,raw_steps)
                raw.append(r.cpu().numpy())
            if need_iid:
                r=torch.where(qt,torch.expm1((mu+scale*noise).clamp_min(0)),torch.zeros_like(mu))
                iid.append(r.cpu().numpy())
        ens=np.stack(ens);raw=np.stack(raw) if raw else None;iid=np.stack(iid) if iid else None
        p.require(np.isfinite(ens).all() and (ens>=0).all(),"Invalid ensemble")
        for i,case in enumerate(cases):
            yy=y[i,0].numpy().astype(np.float64);qq=q[i,0].numpy().astype(bool)
            yield case,int(width[i]),yy,qq,c1[i,0],ens[:,i,0].astype(np.float64),\
                None if raw is None else raw[:,i,0].astype(np.float64),None if iid is None else iid[:,i,0].astype(np.float64)
        if (batch+1)%10==0:print("Sampling batch",batch+1,"steps",steps,"draws",draws,flush=True)

def step_sweep(model,base,tune,device,a,scale,steps,draws,report,dest,review,smoke):
    sweep={}
    for s in sorted(steps,key=lambda n:(n!=20,n)):
        sweep[str(s)]={}
        for y,items in tune.items():
            start=time.perf_counter();rows={n:[] for n in draws}
            for case,w,g,q,c1,z,_,_ in generate(model,base,items,device,a,scale,s,max(draws)):
                for n in draws:
                    v=z[:n];rows[n].append(row(case,w,v.mean(0),g,q,v))
            sweep[str(s)][y]={"metrics":{str(n):summary(v) for n,v in rows.items()},
                             "seconds_all_prefixes":time.perf_counter()-start}
            report["sampling_sweep"]=sweep
            if s==20 and not smoke:
                old=review["history"][-1]["validation"][y]
                obs=sweep[str(s)][y]["metrics"]["8"]
                diff={"rmse":abs(obs["point"]["all"]["rmse"]-old["point"]["ensemble_mean"]["all"]["rmse"]),
                      "crps":abs(obs["probability"]["all"]["crps"]-old["probabilistic"]["all"]["crps"])}
                report.setdefault("selection_reproduction",{})[y]=diff
                p.require(max(diff.values())<=5e-5,"Original Stage9 selection reproduction differs "+y)
            p.write_json(dest,report)
            print("Sweep",s,y,flush=True)
    scores={s:float(np.mean([sweep[str(s)][y]["metrics"][str(max(draws))]["probability"]["all"]["crps"] for y in tune])) for s in steps}
    best=min(scores.values())
    chosen=min(s for s,v in scores.items() if v<=best*(1+GUARD))
    report["sampling_selection"]={"steps":chosen,"draws":max(draws),"scores":{str(k):v for k,v in scores.items()},
        "rule":"fewest steps within 1% of minimum equal-year empirical CRPS at largest ensemble"}
    return chosen

def fit(model,base,tune,device,a,scale,steps,draws):
    # All three widths present, equal acquisition then width weighting equals
    # equal sector weighting within each year. No remaining-cohort labels used.
    tables={name:{y:[] for y in tune} for name in ("diffusion","iid")}
    points={}
    for y,items in tune.items():
        vals={name:np.zeros((len(GRID),2),np.float64) for name in tables}
        rows={lam:[] for lam in BLENDS};n=0
        for case,w,g,q,c1,z,_,iid in generate(model,base,items,device,a,scale,steps,draws,need_iid=True):
            n+=1;truth=g[q];c=c1[q]
            for name,v in (("diffusion",z),("iid",iid)):
                vq=v[:,q];logs=np.log1p(vq);center=logs.mean(0)
                for i,(mix,spread,shift) in enumerate(GRID):
                    zz=vq if GRID[i]==IDENTITY else np.expm1(np.maximum(0,(1-mix)*np.log1p(c)+mix*center+shift+spread*(logs-center)))
                    vals[name][i]+=quick(zz,truth)
            for lam in BLENDS:
                rows[lam].append(dict(case=case,width=w,**b.metrics((1-lam)*c1+lam*z.mean(0),g,q)))
        p.require(n==3*len(items),"Fit sector count")
        for name in tables:tables[name][y]=(vals[name]/n).tolist()
        points[y]={str(lam):b.aggregate(v) for lam,v in rows.items()}
    picks={};details={}
    for name,table in tables.items():
        raw=GRID.index(IDENTITY)
        eligible=[i for i in range(len(GRID)) if all(table[y][i][0]<=table[y][raw][0]*(1+GUARD) for y in tune)]
        def rank(i):
            return (float(np.mean([abs(table[y][i][1]-.8) for y in tune])),
                    float(np.mean([table[y][i][0] for y in tune])),i)
        i=min(eligible,key=rank);j=min(range(len(GRID)),key=lambda i:np.mean([table[y][i][0] for y in tune]))
        picks[name]=GRID[i]
        details[name]={"selected":list(GRID[i]),"min_crps_candidate":list(GRID[j]),
            "grid":[{"params":list(v),"years":{y:{"crps":table[y][k][0],"coverage80":table[y][k][1]} for y in tune}} for k,v in enumerate(GRID)],
            "rule":"min mean absolute deviation from 0.8 coverage; each year's CRPS <= raw *1.01; ties lower CRPS"}
    def point_rmse(lam):return float(np.mean([points[y][str(lam)]["all"]["rmse"] for y in tune]))
    eligible=[lam for lam in BLENDS if all(points[y][str(lam)]["all"]["rmse"]<=points[y]["0.0"]["all"]["rmse"]*(1+GUARD) for y in tune)]
    def structure(lam):
        v=[]
        for y in tune:
            for key in ("strong_rmse","peak_abs_error","edge_mae"):
                r=points[y]["0.0"]["all"][key];a=points[y][str(lam)]["all"][key]
                if r is not None and r>0 and a is not None:v.append(a/r)
        return float(np.mean(v)) if v else None
    valid=[lam for lam in eligible if structure(lam) is not None]
    lam=min(valid,key=lambda v:(structure(v),point_rmse(v),v)) if valid else min(eligible,key=point_rmse)
    return picks,lam,{"distribution_calibration":details,"point_blend":{"selected_lambda":lam,
        "min_rmse_lambda":min(BLENDS,key=point_rmse),"metrics":points,"structure_scores":{str(v):structure(v) for v in BLENDS},
        "rule":"min equal-year normalized strong RMSE/peak AE/edge MAE within 1% C1 RMSE each year; separate point product"}}

def final_eval(model,base,items,tune,device,a,scale,steps,draws,picks,lam,raw_steps,raw_draws,report,dest,out,review,smoke):
    report["assessment"]={};report["reproduction"]={}
    with (out/"per_sector.jsonl").open("w",encoding="utf-8") as stream:
        for y,v in items.items():
            tune_ids={a[0]["case"] for a in tune[y]};rows=defaultdict(list);start=time.perf_counter()
            inter={(r["case"],r["width"]):r for r in b.baselines(v)["periodic_interpolation"]}
            for case,w,g,q,c1,z,raw,iid in generate(model,base,v,device,a,scale,steps,draws,raw_steps,raw_draws,True):
                for name,e in (("raw_stage9",raw),("diffusion",z),("diffusion_calibrated",transform(z,c1,q,picks["diffusion"])),
                               ("iid",iid),("iid_calibrated",transform(iid,c1,q,picks["iid"]))):
                    r=row(case,w,e.mean(0),g,q,e,True)
                    if name in ("raw_stage9","diffusion","diffusion_calibrated"):r["member_point"]=mean_members(e,g,q)
                    rows[name].append(r)
                rows["C1"].append(row(case,w,c1,g,q,np.stack([c1,c1]),True))
                rows["point_hybrid"].append(row(case,w,(1-lam)*c1+lam*z.mean(0),g,q))
                ir=inter[(case,w)];rows["interpolation"].append(dict(case=case,width=w,point={k:v for k,v in ir.items() if k not in ("case","width")},prob=None))
                for name in rows:
                    r=rows[name][-1];stream.write(json.dumps(dict(year=y,cohort="tune" if case in tune_ids else "remaining",method=name,**r),allow_nan=False)+"\n")
            report["assessment"][y]={}
            for cohort in ("all","tune","remaining"):
                selected={name:[r for r in rr if cohort=="all" or (r["case"] in tune_ids)==(cohort=="tune")] for name,rr in rows.items()}
                rec={"metrics":{name:summary(rr) for name,rr in selected.items()},"contrasts":{}}
                for name in ("raw_stage9","diffusion","diffusion_calibrated","iid_calibrated","point_hybrid"):
                    rec["contrasts"][name+"_vs_C1_rmse"]=paired_delta(selected[name],selected["C1"],"rmse","point")
                for name,ref in (("diffusion","iid"),("diffusion_calibrated","iid_calibrated"),("diffusion_calibrated","diffusion"),("diffusion_calibrated","C1")):
                    rec["contrasts"][name+"_vs_"+ref+"_crps"]=paired_delta(selected[name],selected[ref],"crps","prob")
                report["assessment"][y][cohort]=rec
            ref=review["final_validation"][y]
            observed=report["assessment"][y]["all"]["metrics"]["raw_stage9"]
            diffs={"rmse":abs(observed["point"]["all"]["rmse"]-ref["point"]["ensemble_mean"]["all"]["rmse"]),
                   "crps":abs(observed["probability"]["all"]["crps"]-ref["probabilistic"]["all"]["crps"])}
            report["reproduction"][y]=diffs
            if not smoke:p.require(max(diffs.values())<=5e-5,"Original Stage9 full-cohort reproduction differs "+y)
            report["assessment"][y]["seconds"]=time.perf_counter()-start
            stream.flush();p.write_json(dest,report)

def self_test():
    d.self_test()
    q=np.array([[True,False],[True,True]])
    g=np.array([[0.,0.],[1.,2.]])
    z=np.stack([g,g*2])
    assert np.array_equal(transform(z,g,q,IDENTITY),z)
    v=transform(z,g,q,(.5,1.5,-.05))
    assert (v>=0).all() and (v[:,~q]==0).all()
    crps,cov=quick(z[:,q],g[q])
    ref=d.probability_metrics(z,g,q)
    assert abs(crps-ref["crps"])<1e-12 and abs(cov-ref["coverage80"])<1e-12
    h=diagnostics(z,g,q,"self",0)
    assert abs(sum(h[f"rank_bin_{i}"] for i in range(10))-1)<1e-12
    assert h["brier_zero"]==0 and h["brier_strong"]==0
    assert len(GRID)==36 and IDENTITY in GRID
    print("Stage9.3 CPU transform, probability scoring, tie-aware rank and zero events PASS")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true");ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--device",default="npu:0")
    ap.add_argument("--data-root",type=Path,default=p.OUT/"5b_full_qc")
    ap.add_argument("--expanded-root",type=Path,default=p.OUT/"6a_expanded_corpus")
    ap.add_argument("--stage7-result",type=Path,default=p.OUT/"stage7_loss_train/stage7_loss_summary.json")
    ap.add_argument("--stage9-result",type=Path,default=p.OUT/"stage9_diffusion_train/stage9_diffusion_summary.json")
    ap.add_argument("--output-root",type=Path)
    args=ap.parse_args()
    if args.self_test:self_test();return
    out=(args.output_root or p.OUT/("stage9_calibrate_smoke" if args.smoke else "stage9_calibrate")).resolve()
    roots=[p.ROOT,args.data_root.resolve(),args.expanded_root.resolve(),args.stage7_result.parent.resolve(),args.stage9_result.parent.resolve()]
    p.require(all(out!=r and r not in out.parents and out not in r.parents for r in roots),"Independent output required")
    out.mkdir(parents=True,exist_ok=False)
    dest=out/"stage9_calibrate_summary.json"
    report={"stage":"9.3","status":"running","errors":[],"reserved_years_opened":False,"training_performed":False,
            "script_sha256":p.sha(Path(__file__)),"source_report_sha256":REPORT_SHA,"source_checkpoint_sha256":BEST_SHA,
            "device":args.device,"smoke":args.smoke,"policy":{"development_only":True,"tune":"original 48/year",
            "remaining":"240/year disjoint from diffusion checkpoint selection, but previously evaluated development observations",
            "ensemble_sizes":list(DRAWS),"steps":list(STEPS),"calibration_params":["C1-to-log-ensemble-center mix","log-spread multiplier","log-offset"],
            "rank":"randomized verification rank with ties; sector then acquisition weighting",
            "point_hybrid":"physical-space interpolation of C1 and raw ensemble mean, not probability distribution mean"}}
    try:
        ckpt=args.stage9_result.parent/"best.pth";base_ckpt=args.stage7_result.parent/"C1/best_structure.pth"
        p.require(p.sha(args.stage9_result)==REPORT_SHA and p.sha(ckpt)==BEST_SHA and
                  p.sha(args.stage7_result)==d.S7_SHA and p.sha(base_ckpt)==d.BASE_CKPT,"Frozen evidence fingerprint differs")
        review=json.loads(args.stage9_result.read_text())
        p.require(review["status"]=="diffusion_training_complete" and not review["errors"] and review["reserved_years_opened"] is False
                  and review["completed_epochs"]==30 and review["best_epoch"]==30,"Stage9 gate")
        p.require(p.sha(Path(d.__file__))==review["config"]["script_sha256"],"Diffusion source differs")
        for m in (p,b,exp,identity):p.require(p.sha(Path(m.__file__))==review["config"]["helpers"][m.__name__],"Frozen helper differs")
        p.write_json(dest,report)
        items,tune=load_validation(args,report,review)
        torch.set_num_threads(4)
        if args.device.startswith("npu"):
            import torch_npu
            torch.npu.set_device(args.device)
        elif args.device.startswith("cuda"):torch.cuda.set_device(args.device)
        device=torch.device(args.device)
        state=torch.load(ckpt,map_location="cpu",weights_only=True)
        scale=state["residual_scale"];p.require(scale==review["calibration"]["scale"] and math.isfinite(scale) and scale>0
               and state["base_checkpoint_sha256"]==d.BASE_CKPT and torch.equal(state["alpha_bar"],d.schedule())
               and state["index"]==review["best_epoch"] and state["sampling_steps"]==20,"Checkpoint metadata differs")
        a=state["alpha_bar"].to(device);report["residual_scale"]=scale
        model=d.Denoiser().to(device);model.load_state_dict(state["model"],strict=True);model.eval().requires_grad_(False)
        base=b.UNet().to(device);base.load_state_dict(torch.load(base_ckpt,map_location="cpu",weights_only=True)["model"],strict=True);base.eval().requires_grad_(False)
        steps=(2,4) if args.smoke else STEPS;draws=(2,4) if args.smoke else DRAWS
        report["actual_steps"]=list(steps);report["actual_draws"]=list(draws)
        chosen=step_sweep(model,base,tune,device,a,scale,steps,draws,report,dest,review,args.smoke)
        picks,lam,details=fit(model,base,tune,device,a,scale,chosen,max(draws))
        report["fit"]=details;report["selected_config"]={"steps":chosen,"draws":max(draws),
            "diffusion_calibration":list(picks["diffusion"]),"iid_calibration":list(picks["iid"]),"point_lambda":lam}
        p.write_json(dest,report);print("Selected",report["selected_config"],flush=True)
        final_eval(model,base,items,tune,device,a,scale,chosen,max(draws),picks,lam,4 if args.smoke else 20,
                   2 if args.smoke else 16,report,dest,out,review,args.smoke)
        report["status"]="smoke_complete" if args.smoke else "sampling_calibration_complete"
    except Exception as exc:
        import traceback
        report["status"]="blocked";report["errors"].append(type(exc).__name__+": "+str(exc));report["traceback"]=traceback.format_exc()
    finally:p.write_json(dest,report)
    print("Return only:",dest,report["status"],flush=True)
    if report["status"]=="blocked":raise SystemExit(2)

if __name__=="__main__":main()
