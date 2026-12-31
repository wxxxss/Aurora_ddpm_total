#!/usr/bin/env python3
# 固定预算微调
# 方法　固定起始权重、掩膜顺序和学习率，比较通量及边缘损失对验证结果的影响。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage7_train.py

"""Stage 7: controlled full-corpus fine-tuning of the frozen A2 U-Net.
No OVATION or solar. Same checkpoint, masks, order, LR and budget in all arms.
Physical Huber and signed edge Huber only on legitimate observed support.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage7_train.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import json
import math
import random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
import stage5b_prepare as p
import stage6a_direct as b
import stage6a_train_expanded as exp
import stage6b_prepare_prior as prior

REVIEW_SHA="4728d6a10e89a2f20f3b3217fbb9eb3961c1c705bb634d127deb99ad52484665"
ARMS={"log_control":(0.,0.),"physical":(.2,0.),"physical_edge":(.2,.1)}
BS=16
SEED=b.SEED
MASK_OFFSET=200

def mean_mask(v,m):
    # Equal acquisition weights; an acquisition with no eligible edges
    # contributes zero to that edge component.
    dims=(1,2,3)
    return (torch.where(m,v,torch.zeros_like(v)).sum(dims)/m.sum(dims).clamp_min(1)).mean()

def losses(z,y,q,x,arm):
    llog=b.loss_fn(z,y,q)
    a,c=ARMS[arm]
    if not a and not c:return llog,(llog,llog.detach()*0,llog.detach()*0)
    q=q.bool();k=x[:,1:2]>.5
    # Never exponentiate unconstrained outside-target predictions.
    # K is hard-preserved, and raw missing cells never enter edge supervision.
    zq=torch.where(q,z,torch.zeros_like(z))
    p.require(bool(torch.isfinite(zq).all().item()) and bool((zq<80).all().item()),"Unsafe physical inverse")
    pred=torch.where(k,y,torch.expm1(zq))
    phys=mean_mask(F.smooth_l1_loss(pred,y,reduction="none",beta=1.),q)
    edge=llog.detach()*0
    if c:
        s=k|q
        ml=s[:,:,1:,:]&s[:,:,:-1,:]&(q[:,:,1:,:]|q[:,:,:-1,:])
        mm=s&torch.roll(s,-1,dims=3)&(q|torch.roll(q,-1,dims=3))
        pl=pred[:,:,1:,:]-pred[:,:,:-1,:];yl=y[:,:,1:,:]-y[:,:,:-1,:]
        pm=torch.roll(pred,-1,dims=3)-pred;ym=torch.roll(y,-1,dims=3)-y
        el=F.smooth_l1_loss(pl,yl,reduction="none",beta=1.)
        em=F.smooth_l1_loss(pm,ym,reduction="none",beta=1.)
        dims=(1,2,3)
        edge=((torch.where(ml,el,torch.zeros_like(el)).sum(dims)+torch.where(mm,em,torch.zeros_like(em)).sum(dims))/
              (ml.sum(dims)+mm.sum(dims)).clamp_min(1)).mean()
    return llog+a*phys+c*edge,(llog,phys,edge)

def self_test():
    exp.self_test()
    torch.set_num_threads(2)
    # An isolated seam edge: Q at MLT=0, K at MLT=95.
    y=torch.zeros(1,1,80,96);q=torch.zeros_like(y,dtype=torch.bool)
    q[0,0,40,0]=True;y[0,0,40,0]=2.;y[0,0,40,95]=1.
    x=torch.zeros(1,5,80,96);x[0,1,40,95]=1.;x[0,0,40,95]=math.log(2)
    z=torch.zeros_like(y,requires_grad=True)
    l,parts=losses(z,y,q,x,"physical_edge")
    assert torch.allclose(parts[1],torch.tensor(1.5)) and torch.allclose(parts[2],torch.tensor(1.5))
    l.backward()
    assert torch.isfinite(z.grad).all() and torch.count_nonzero(z.grad).item()==1
    y2=y.clone();y2[0,0,0,50]=10000.
    z2=z.detach().clone();z2[0,0,0,50]=1000.
    assert torch.equal(l.detach(),losses(z2,y2,q,x,"physical_edge")[0])
    # K-K and unobserved edges are not supervised, even if their truth changes.
    assert torch.equal(losses(z2,y2,q,x,"log_control")[0],b.loss_fn(z2,y2,q))
    z3=torch.log1p(y)
    assert all(abs(float(v))<1e-6 for v in losses(z3,y,q,x,"physical_edge")[1])
    s=np.ones((80,96),bool);g=np.ones((80,96),np.float32)
    hold=p.holdouts(s,"7-test")[0][2]
    xx,_=b.inputs(g,s,hold)
    model=b.UNet();out=model(torch.from_numpy(xx[None]))
    loss,_=losses(out,torch.from_numpy(g[None,None]),torch.from_numpy(hold[None,None]),torch.from_numpy(xx[None]),"physical_edge")
    loss.backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())
    print("7 physical Huber, signed periodic edge, support isolation and gradient tests PASS")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--device",default="npu:0")
    ap.add_argument("--epochs",type=int,default=15)
    ap.add_argument("--data-root",type=Path,default=p.OUT/"5b_full_qc")
    ap.add_argument("--expanded-root",type=Path,default=p.OUT/"6a_expanded_corpus")
    ap.add_argument("--expanded-result",type=Path,default=p.OUT/"stage6a_expanded_train/stage6a_expanded_train_summary.json")
    ap.add_argument("--review",type=Path,default=p.OUT/"stage6b_train/stage6b_train_summary.json")
    ap.add_argument("--output-root",type=Path)
    args=ap.parse_args()
    if args.self_test:self_test();return
    p.require(args.epochs>=1,"Positive epoch budget")
    out=(args.output_root or p.OUT/("stage7_smoke" if args.smoke else "stage7_train")).resolve()
    roots=[p.ROOT,args.data_root.resolve(),args.expanded_root.resolve(),args.expanded_result.parent.resolve(),args.review.parent.resolve()]
    p.require(all(out!=r and r not in out.parents and out not in r.parents for r in roots),"Independent output required")
    if args.resume:p.require(out.is_dir(),"No run directory")
    else:out.mkdir(parents=True,exist_ok=False)
    import fcntl
    lock=(out/"run.lock").open("a");fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    dest=out/"stage7_summary.json"
    config={"script_sha256":p.sha(Path(__file__)),"helpers":{m.__name__:p.sha(Path(m.__file__)) for m in (p,b,exp,prior)},
        "review_sha256":REVIEW_SHA,"expanded_result_sha256":prior.RESULT_SHA,"initial_checkpoint_sha256":prior.BEST_SHA,
        "data_root":str(args.data_root.resolve()),"expanded_root":str(args.expanded_root.resolve()),
        "expanded_result":str(args.expanded_result.resolve()),"review":str(args.review.resolve()),
        "device":args.device,"epochs":args.epochs,"smoke":args.smoke}
    report={"stage":"7","status":"running","config":config,"reserved_years_opened":False,"prior_or_solar_input":False,
        "seed":SEED,"batch_size":BS,"policy":{"arms":{k:list(v) for k,v in ARMS.items()},
        "loss":"log MSE + a physical Huber + c signed edge Huber; F0=1, beta=1 in physical units",
        "edge":"both endpoints observed, at least one Q; known values hard preserved; periodic MLT; no MLAT wrap",
        "optimizer":"fresh AdamW lr 5e-5 wd 1e-4, FP32, clip 1; cosine eta_min 1e-6",
        "same_initial_checkpoint":True,"same_order_and_masks":True,"mask_epoch_offset":MASK_OFFSET,
        "selection":"minimum equal-year acquisition-mean physical RMSE within each arm; epoch zero included",
        "fixed_epochs":args.epochs},"arms":{},"errors":[]}
    try:
        p.require(p.sha(args.review)==REVIEW_SHA,"6b.2 review fingerprint changed")
        review=json.loads(args.review.read_text())
        p.require(review["status"]=="paired_training_complete" and not review["errors"] and review["reserved_years_opened"] is False,"6b.2 gate")
        ckfile=args.expanded_result.parent/"best.pth"
        p.require(p.sha(args.expanded_result)==prior.RESULT_SHA and p.sha(ckfile)==prior.BEST_SHA,"Frozen A2 changed")
        base=json.loads(args.expanded_result.read_text())
        p.require(base["status"]=="expanded_training_complete" and not base["errors"] and base["reserved_years_opened"] is False,"A2 gate")
        p.require(config["helpers"][b.__name__]==base["config"]["base_module_sha256"] and
                  config["helpers"][exp.__name__]==base["config"]["script_sha256"],"Training helpers changed")
        if args.resume:p.require(json.loads(dest.read_text())["config"]==config,"Resume config changed")
        p.write_json(dest,report)
        _,old=b.load_manifest(args.data_root,report);new=exp.load_expanded(args.expanded_root)
        trrefs=[(args.data_root,r) for r in old["train"]]+[(args.expanded_root,r) for r in new if r["role"]=="train"]
        vr={"2007":[(args.data_root,r) for r in old["validation"]],
            "2015":[(args.expanded_root,r) for r in new if r["role"]=="validation"]}
        refs=trrefs+vr["2007"]+vr["2015"]
        p.require(len(trrefs)==29145 and {y:len(v) for y,v in vr.items()}=={"2007":4895,"2015":4924}
                  and len({r["case"] for _,r in refs})==len(refs) and len({r["source"] for _,r in refs})==len(refs),"Merged identity/count")
        if args.smoke:
            trrefs=trrefs[:4]+trrefs[-4:];vr={y:v[:8] for y,v in vr.items()}
        def load(rows,training,label):
            items=[]
            for i,(root,r) in enumerate(rows,1):
                items.append(exp.compact(root,r,training))
                if i%2000==0 or i==len(rows):print(label,i,len(rows),flush=True)
            return items
        tr=load(trrefs,True,"train");va={y:load(v,False,"validation "+y) for y,v in vr.items()}
        sel={y:v if args.smoke else b.val_subset(v) for y,v in va.items()}
        ids={y:[a[0]["case"] for a in v] for y,v in sel.items()}
        if not args.smoke:p.require(ids==base["selection_case_ids"],"Fixed validation cohort changed")
        report["data_counts"]={"train":len(tr),"validation":{y:len(v) for y,v in va.items()}}
        report["selection_case_ids"]=ids
        torch.set_num_threads(4)
        if args.device.startswith("npu"):
            import torch_npu
            torch.npu.set_device(args.device)
        elif args.device.startswith("cuda"):torch.cuda.set_device(args.device)
        device=torch.device(args.device)
        def seed():
            random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
            if args.device.startswith("npu"):torch.npu.manual_seed_all(SEED)
            elif args.device.startswith("cuda"):torch.cuda.manual_seed_all(SEED)
        seed();initial=torch.load(ckfile,map_location="cpu",weights_only=True)
        model=b.UNet().to(device);model.load_state_dict(initial["model"],strict=True)
        loaders={y:exp.loader(v) for y,v in sel.items()}
        start=exp.scores(model,loaders,device);startscore=exp.composite(start)
        if not args.smoke:
            for y in sel:
                ref=base["paired_selection_results"][y]["expanded_selected"]["all"]["rmse"]
                p.require(abs(start[y]["all"]["rmse"]-ref)<=5e-5,"Frozen A2 score differs "+y)
        report["initial_validation"]=start;report["initial_score"]=startscore
        epochs=1 if args.smoke else args.epochs
        bests={}
        for arm in ARMS:
            folder=out/arm;folder.mkdir(exist_ok=args.resume);statefile=folder/"training_state.pth"
            seed();model.load_state_dict(initial["model"],strict=True)
            opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=1e-4)
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-6)
            train=b.Samples(tr,True)
            history=[];done=updates=presentations=0
            best=exp.snapshot(model,arm,0,0,startscore)
            if args.resume and statefile.is_file():
                state=torch.load(statefile,map_location="cpu",weights_only=True)
                p.require(state["config"]==config and state["arm"]==arm,"State config changed")
                model.load_state_dict(state["model"],strict=True);opt.load_state_dict(state["optimizer"]);sch.load_state_dict(state["scheduler"])
                history=state["history"];best=state["best"];done=state["done"];updates=state["updates"];presentations=state["presentations"]
            for i in range(done,epochs):
                train.epoch=MASK_OFFSET+i;model.train();tot=np.zeros(4,np.float64);count=0
                order=exp.sample_indices(len(tr),len(tr),7,i);lr=float(opt.param_groups[0]["lr"])
                for x,y,q,_,_ in DataLoader(Subset(train,order),batch_size=BS,shuffle=False,num_workers=0):
                    x=x.to(device);y=y.to(device);q=q.to(device)
                    opt.zero_grad(set_to_none=True);loss,parts=losses(model(x),y,q,x,arm)
                    p.require(bool(torch.isfinite(loss).item()),"Nonfinite loss")
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    p.require(bool(torch.isfinite(norm).item()),"Nonfinite gradient")
                    opt.step();updates+=1;presentations+=len(x);count+=len(x)
                    tot+=np.array([float(v.detach().item()) for v in (loss,*parts)])*len(x)
                val=exp.scores(model,loaders,device);score=exp.composite(val)
                p.require(math.isfinite(score),"Nonfinite validation")
                sch.step();done=i+1
                if score<best["selection_rmse"]:best=exp.snapshot(model,arm,done,updates,score)
                history.append(dict(epoch=done,updates=updates,presentations=presentations,
                    loss_components=dict(zip(("total","log","physical","edge"),(tot/count).tolist())),
                    validation=val,balanced_rmse=score,lr=lr,next_lr=float(opt.param_groups[0]["lr"])))
                exp.atomic_save(dict(config=config,arm=arm,done=done,updates=updates,presentations=presentations,history=history,
                    best=best,model=exp.cpu_tree(model.state_dict()),optimizer=exp.cpu_tree(opt.state_dict()),scheduler=sch.state_dict()),statefile)
                report["arms"][arm]=dict(history=history,completed_epochs=done,updates=updates,presentations=presentations,best_epoch=best["index"],best_score=best["selection_rmse"])
                p.write_json(dest,report);print(arm,f"epoch {done}/{epochs} RMSE={score:.6f} loss={tot[0]/count:.6f}",flush=True)
            p.require(done==epochs and updates==epochs*math.ceil(len(tr)/BS) and presentations==epochs*len(tr),"Budget mismatch")
            # Save both exact-budget endpoint and best RMSE; a structural loss
            # might be useful even if epoch zero wins RMSE selection.
            endpoint=exp.snapshot(model,arm,done,updates,history[-1]["balanced_rmse"])
            exp.atomic_save(best,folder/"best.pth");exp.atomic_save(endpoint,folder/"endpoint.pth")
            bests[arm]=best;bests[arm+"_endpoint"]=endpoint
            report["arms"][arm]=dict(history=history,completed_epochs=done,updates=updates,presentations=presentations,
                best_epoch=best["index"],best_score=best["selection_rmse"],checkpoint_sha256=p.sha(folder/"best.pth"),
                endpoint_sha256=p.sha(folder/"endpoint.pth"))
            p.write_json(dest,report)
        report["paired_results"]={};report["paired_contrasts"]={};report["full_validation"]={}
        candidates={"frozen_A2":initial,**bests}
        with (out/"selection_per_sector.jsonl").open("w") as mf,(out/"full_validation_per_sector.jsonl").open("w") as vf:
            for y,items in sel.items():
                comparisons=b.baselines(items)
                for name,ck in candidates.items():
                    model.load_state_dict(ck["model"],strict=True);comparisons[name]=b.evaluate(model,loaders[y],device)
                report["paired_results"][y]={name:b.aggregate(rows) for name,rows in comparisons.items()}
                report["paired_contrasts"][y]={a:{r:exp.contrast(comparisons[a],comparisons[r]) for r in
                    ("frozen_A2","log_control" if not a.endswith("_endpoint") else "log_control_endpoint",
                     "physical" if not a.endswith("_endpoint") else "physical_endpoint") if r!=a}
                    for a in bests}
                for name,rows in comparisons.items():
                    for r in rows:mf.write(json.dumps(dict(year=y,method=name,**r),allow_nan=False)+"\n")
                report["full_validation"][y]={}
                for name in candidates:
                    model.load_state_dict(candidates[name]["model"],strict=True)
                    rows=b.evaluate(model,exp.loader(va[y]),device)
                    report["full_validation"][y][name]=b.aggregate(rows)
                    for r in rows:vf.write(json.dumps(dict(year=y,method=name,**r),allow_nan=False)+"\n")
                p.write_json(dest,report)
        report["status"]="smoke_complete" if args.smoke else "loss_ablation_complete"
    except Exception as exc:
        import traceback
        report["status"]="blocked";report["errors"].append(type(exc).__name__+": "+str(exc));report["traceback"]=traceback.format_exc()
    finally:p.write_json(dest,report)
    print("Return only:",dest,report["status"],flush=True)
    if report["status"]=="blocked":raise SystemExit(2)

if __name__=="__main__":main()
