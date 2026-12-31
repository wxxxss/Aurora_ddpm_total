#!/usr/bin/env python3
# 先验输入与残差参数化
# 方法　固定样本和训练预算，比较使用先验及不同预测目标的表现。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage6b_train.py

"""6b.2: equal-data/equal-budget prior input and residual parameterization controls."""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage6b_train.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import hashlib
import json
import math
import os
import random
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Subset
import stage5b_prepare as p
import stage6a_direct as b
import stage6a_train_expanded as exp
import stage6b_prepare_prior as prior

REPORT_SHA="90cbb95b717dcc2fb5e65df25aa0e56256d292eb1e751a40cb17b7602c7f41ab"
NEW_MANIFEST="f0024c1a5ad93dd6eee1c83983a0971ff69c93645eab1bbb0f5302f3fd31da40"
ARMS=("no_prior","prior_input","prior_residual")
BS=16
SEED=b.SEED
FLOOR=.05

def features(g,s,q,logprior,arm):
    x,k=b.inputs(g,s,q)
    channel=np.zeros_like(logprior) if arm=="no_prior" else logprior
    return np.concatenate([x,channel[None]],axis=0)

class Samples(Dataset):
    def __init__(self,items,arm,training=False):
        self.items=items;self.arm=arm;self.training=training;self.epoch=0
        self.index=None if training else [(i,w) for i,a in enumerate(items) for w in range(3) if a[3][w].any()]
    def __len__(self):return len(self.items) if self.training else len(self.index)
    def __getitem__(self,idx):
        if self.training:
            r,g,s,qs,opt,lp=self.items[idx]
            seed=int.from_bytes(hashlib.sha256(f"{SEED}:{self.epoch}:{r['case']}".encode()).digest()[:8],"little")
            rng=np.random.default_rng(seed)
            w=int(rng.choice(np.flatnonzero(opt.any(axis=1))))
            j=int(rng.choice(np.flatnonzero(opt[w])))
            q=s&b.BAND[:,None]&b.REGIONS[w,j][None,:]
        else:
            i,w=self.index[idx];r,g,s,qs,opt,lp=self.items[i];q=qs[w]
        return features(g,s,q,lp,self.arm),g[None],q[None],r["case"],w

class Model(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.enc=nn.ModuleList([b.block(6,32),b.block(32,64),b.block(64,128)])
        self.mid=b.block(128,256)
        self.dec=nn.ModuleList([b.block(384,128),b.block(192,64),b.block(96,32)])
        self.head=nn.Conv2d(32,1,1)
        nn.init.normal_(self.head.weight,std=.01);nn.init.constant_(self.head.bias,-3.)
    def forward(self,x):
        lp=x[:,5:6]
        skip=[]
        for layer in self.enc:
            x=layer(x);skip.append(x);x=F.avg_pool2d(x,2)
        x=self.mid(x)
        for layer,s in zip(self.dec,reversed(skip)):
            x=layer(torch.cat([F.interpolate(x,size=s.shape[-2:],mode="nearest"),s],1))
        h=self.head(x)
        if self.arm=="prior_residual":
            # Inverse softplus of floored log-prior; signed correction in
            # unconstrained latent coordinate. No upper flux cap.
            z0=lp.clamp_min(FLOOR)
            anchor=z0+torch.log1p(-torch.exp(-z0))
            h=anchor+(h+3.)
        return F.softplus(h)

def seed_all(device):
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    if device.startswith("npu"):torch.npu.manual_seed_all(SEED)
    elif device.startswith("cuda"):torch.cuda.manual_seed_all(SEED)

def loader(items,arm):
    return DataLoader(Samples(items,arm),batch_size=BS,shuffle=False,num_workers=0)

def self_test():
    prior.self_test()
    torch.set_num_threads(2)
    g=np.arange(7680,dtype=np.float32).reshape(80,96)/100
    s=np.ones_like(g,bool);q=p.holdouts(s,"6b-test")[0][2]
    lp=np.log1p(np.linspace(0,20,7680,dtype=np.float32).reshape(80,96))
    altered=g.copy();altered[q]=1e6
    init=None
    for arm in ARMS:
        seed_all("cpu");model=Model(arm)
        weights=model.state_dict()
        if init is None:init={k:v.clone() for k,v in weights.items()}
        else:assert all(torch.equal(v,init[k]) for k,v in weights.items())
        x=features(g,s,q,lp,arm)
        assert np.array_equal(x,features(altered,s,q,lp,arm))
        if arm=="no_prior":assert np.array_equal(x,features(g,s,q,lp+10,arm))
        xx=torch.from_numpy(x[None]);y=torch.from_numpy(g[None,None]);qt=torch.from_numpy(q[None,None])
        z=model(xx)
        assert z.shape==(1,1,80,96) and torch.isfinite(z).all() and (z>=0).all()
        b.loss_fn(z,y,qt).backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())
        if arm=="prior_residual":
            with torch.no_grad():
                model.head.weight.zero_();model.head.bias.fill_(-3)
                assert torch.allclose(model(xx),torch.from_numpy(lp[None,None]).clamp_min(FLOOR),atol=1e-5)
    print("6b.2 identical initialization, no hidden target, prior ablation, residual anchor, forward/backward PASS")

def load_items(args,report,review):
    _,old=b.load_manifest(args.data_root,report)
    new=exp.load_expanded(args.expanded_root)
    refs=[(args.data_root,r) for role in old for r in old[role] if r["solar_status"]=="raw_complete"]+[
        (args.expanded_root,r) for r in new if r["solar_status"]=="raw_complete"]
    p.require(Counter(r["month"][:4] for _,r in refs)==Counter(prior.EXPECTED) and
              len({r["case"] for _,r in refs})==len(refs)==21553,"Paired counts/identity")
    indices={}
    for root,sha,n in ((args.old_prior_root,prior.OLD_PRIOR_MANIFEST,6456),(args.new_prior_root,NEW_MANIFEST,15097)):
        mf=root/"prior_manifest.jsonl"
        p.require(p.sha(mf)==sha,"Prior manifest changed")
        rows=[json.loads(l) for l in mf.read_text().splitlines() if l.strip()]
        index={r["case"]:r for r in rows}
        p.require(len(rows)==len(index)==n and all(r["status"]=="generated" for r in rows),"Prior manifest invalid")
        indices[root]=index
    tr=[(root,r) for root,r in refs if r["role"]=="train"]
    vr={y:[(root,r) for root,r in refs if r["role"]=="validation" and r["month"].startswith(y)] for y in ("2007","2015")}
    p.require(len(tr)==15811 and {y:len(v) for y,v in vr.items()}=={"2007":3344,"2015":2398},"Split count")
    if args.smoke:
        tr=tr[:4]+tr[-4:];vr={y:v[:8] for y,v in vr.items()}
    def load(rows,training,label):
        items=[]
        for i,(root,r) in enumerate(rows,1):
            r,g,s,q,opt=b.check_sample(root,r)
            pr=args.old_prior_root if root==args.data_root else args.new_prior_root
            lp=np.log1p(prior.read_prior(pr,r,indices[pr][r["case"]])).astype(np.float32)
            items.append(({k:r[k] for k in ("case","month","start")},g,s,None if training else q,opt,lp))
            if i%2000==0 or i==len(rows):print(label,i,len(rows),flush=True)
        return sorted(items,key=lambda a:(a[0]["start"],a[0]["case"]))
    train=load(tr,True,"train")
    val={y:load(v,False,"validation "+y) for y,v in vr.items()}
    if args.smoke:sel=val
    else:
        sel={y:b.val_subset(items) for y,items in val.items()}
        p.require({y:[a[0]["case"] for a in v] for y,v in sel.items()}==review["selection_case_ids"],"Fixed paired selection cohort changed")
    report["data_counts"]={"train":len(train),"validation":{y:len(v) for y,v in val.items()}}
    report["selection_case_ids"]={y:[a[0]["case"] for a in v] for y,v in sel.items()}
    return train,val,sel

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--device",default="npu:0")
    ap.add_argument("--epochs",type=int,default=30)
    ap.add_argument("--data-root",type=Path,default=p.OUT/"5b_full_qc")
    ap.add_argument("--expanded-root",type=Path,default=p.OUT/"6a_expanded_corpus")
    ap.add_argument("--old-prior-root",type=Path,default=p.OUT/"5b_prior_repair_v3")
    ap.add_argument("--new-prior-root",type=Path,default=p.OUT/"stage6b_prior")
    ap.add_argument("--expanded-result",type=Path,default=p.OUT/"stage6a_expanded_train/stage6a_expanded_train_summary.json")
    ap.add_argument("--output-root",type=Path)
    args=ap.parse_args()
    if args.self_test:self_test();return
    p.require(args.epochs>=1,"Positive epoch budget")
    out=(args.output_root or p.OUT/("stage6b_smoke" if args.smoke else "stage6b_train")).resolve()
    roots=[p.ROOT,args.data_root.resolve(),args.expanded_root.resolve(),args.old_prior_root.resolve(),
           args.new_prior_root.resolve(),args.expanded_result.parent.resolve()]
    p.require(all(out!=r and r not in out.parents and out not in r.parents for r in roots),"Independent output")
    if args.resume:p.require(out.is_dir(),"No run directory")
    else:out.mkdir(parents=True,exist_ok=False)
    import fcntl
    lock=(out/"run.lock").open("a")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    dest=out/"stage6b_train_summary.json"
    config={"script_sha256":p.sha(Path(__file__)),"helper_sha256":{m.__name__:p.sha(Path(m.__file__)) for m in (p,b,exp,prior)},
        "prior_report_sha256":REPORT_SHA,"new_prior_manifest_sha256":NEW_MANIFEST,
        "old_prior_manifest_sha256":prior.OLD_PRIOR_MANIFEST,
        "data_root":str(args.data_root.resolve()),"expanded_root":str(args.expanded_root.resolve()),
        "old_prior_root":str(args.old_prior_root.resolve()),"new_prior_root":str(args.new_prior_root.resolve()),
        "expanded_result":str(args.expanded_result.resolve()),"device":args.device,"epochs":args.epochs,"smoke":args.smoke}
    report={"stage":"6b.2","status":"running","config":config,"reserved_years_opened":False,"seed":SEED,"batch_size":BS,
        "loss":"unchanged Q-only acquisition-mean log MSE","explicit_solar_input":False,
        "policy":{"arms":list(ARMS),"identical_initial_parameters":True,"identical_masks_and_sample_order":True,
        "optimizer":"AdamW lr 3e-4 wd 1e-4 FP32 gradient clip 1","schedule":"cosine per epoch eta_min 1e-6",
        "fixed_epochs":args.epochs,"selection":"lowest mean of 2007 and 2015 acquisition-mean RMSE",
        "residual":"softplus(inv_softplus(max(log1p(P),0.05))+head+3); not an additive physical flux residual"},
        "arms":{},"errors":[]}
    try:
        rf=args.new_prior_root/"stage6b_prior_summary.json"
        p.require(p.sha(rf)==REPORT_SHA,"6b.1 report changed")
        review=json.loads(rf.read_text())
        p.require(review["status"]=="prior_and_baselines_complete" and not review["errors"] and
                  review["reserved_years_opened"] is False and review["new_prior_generated"]==15097,"6b.1 gate")
        p.require(config["helper_sha256"][prior.__name__]==review["script_sha256"],"Prior helper changed")
        p.require(p.sha(args.expanded_result)==prior.RESULT_SHA and p.sha(args.expanded_result.parent/"best.pth")==prior.BEST_SHA,"Frozen direct model changed")
        base=json.loads(args.expanded_result.read_text())
        p.require(config["helper_sha256"][b.__name__]==base["config"]["base_module_sha256"] and
                  config["helper_sha256"][exp.__name__]==base["config"]["script_sha256"],"Baseline helpers changed")
        if args.resume:
            previous=json.loads(dest.read_text())
            p.require(previous["config"]==config,"Resume configuration changed")
        p.write_json(dest,report)
        tr,va,sel=load_items(args,report,review)
        torch.set_num_threads(4)
        if args.device.startswith("npu"):
            import torch_npu
            torch.npu.set_device(args.device)
        elif args.device.startswith("cuda"):torch.cuda.set_device(args.device)
        device=torch.device(args.device)
        epochs=1 if args.smoke else args.epochs
        bests={}
        for arm in ARMS:
            folder=out/arm;folder.mkdir(exist_ok=args.resume)
            statefile=folder/"training_state.pth"
            seed_all(args.device);model=Model(arm).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-6)
            train=Samples(tr,arm,True)
            loaders={y:loader(v,arm) for y,v in sel.items()}
            history=[];best=None;done=updates=presentations=0
            if args.resume and statefile.is_file():
                state=torch.load(statefile,map_location="cpu",weights_only=True)
                p.require(state["config"]==config and state["arm"]==arm,"State configuration differs")
                model.load_state_dict(state["model"],strict=True);opt.load_state_dict(state["optimizer"]);sch.load_state_dict(state["scheduler"])
                history=state["history"];best=state["best"];done=state["done"];updates=state["updates"];presentations=state["presentations"]
            for i in range(done,epochs):
                train.epoch=i;model.train();total=0.;count=0
                order=exp.sample_indices(len(tr),len(tr),3,i)
                lr=float(opt.param_groups[0]["lr"])
                for x,y,q,_,_ in DataLoader(Subset(train,order),batch_size=BS,shuffle=False,num_workers=0):
                    x=x.to(device);y=y.to(device);q=q.to(device)
                    opt.zero_grad(set_to_none=True);loss=b.loss_fn(model(x),y,q)
                    p.require(bool(torch.isfinite(loss).item()),"Nonfinite loss")
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    p.require(bool(torch.isfinite(norm).item()),"Nonfinite gradient")
                    opt.step();updates+=1;presentations+=len(x);count+=len(x);total+=float(loss.item())*len(x)
                val=exp.scores(model,loaders,device);score=exp.composite(val)
                p.require(math.isfinite(score),"Nonfinite validation score")
                sch.step();done=i+1
                if best is None or score<best["selection_rmse"]:
                    best=exp.snapshot(model,arm,done,updates,score)
                history.append(dict(epoch=done,updates=updates,presentations=presentations,train_log_mse=total/count,
                                    validation=val,balanced_rmse=score,lr=lr,next_lr=float(opt.param_groups[0]["lr"])))
                exp.atomic_save(dict(config=config,arm=arm,done=done,updates=updates,presentations=presentations,
                    history=history,best=best,model=exp.cpu_tree(model.state_dict()),optimizer=exp.cpu_tree(opt.state_dict()),
                    scheduler=sch.state_dict()),statefile)
                report["arms"][arm]={"history":history,"completed_epochs":done,"updates":updates,"presentations":presentations,
                    "best_epoch":best["index"],"best_score":best["selection_rmse"],"parameters":sum(v.numel() for v in model.parameters())}
                p.write_json(dest,report)
                print(arm,f"epoch {done}/{epochs} updates={updates} RMSE={score:.6f} loss={total/count:.6f}",flush=True)
            p.require(done==epochs and updates==epochs*math.ceil(len(tr)/BS) and presentations==epochs*len(tr),"Budget mismatch")
            exp.atomic_save(best,folder/"best.pth")
            bests[arm]=best
            report["arms"][arm]={"history":history,"completed_epochs":done,"updates":updates,"presentations":presentations,
                "best_epoch":best["index"],"best_score":best["selection_rmse"],"parameters":sum(v.numel() for v in model.parameters()),
                "checkpoint_sha256":p.sha(folder/"best.pth")}
            p.write_json(dest,report)
        # Re-evaluate frozen all-data model and non-learned baselines on exact same targets.
        frozen=b.UNet().to(device)
        frozen.load_state_dict(torch.load(args.expanded_result.parent/"best.pth",map_location="cpu",weights_only=True)["model"],strict=True)
        report["paired_results"]={};report["paired_contrasts"]={};report["full_validation"]={}
        with (out/"selection_per_sector.jsonl").open("w") as mf,(out/"full_validation_per_sector.jsonl").open("w") as vf:
            for y,items in sel.items():
                plain=[a[:5] for a in items]
                comparisons=b.baselines(plain)
                comparisons["direct_ovation"]=[];comparisons["ovation_residual_interpolation"]=[]
                for r,g,s,qs,opt,lp in items:
                    pr=np.expm1(lp)
                    for w,q in enumerate(qs):
                        if not q.any():continue
                        for name,pred in (("direct_ovation",pr),("ovation_residual_interpolation",prior.residual_interp(g,s,q,pr))):
                            comparisons[name].append(dict(case=r["case"],width=w,**b.metrics(pred,g,q)))
                comparisons["expanded_direct_unet"]=b.evaluate(frozen,exp.loader(plain),device)
                for arm in ARMS:
                    model=Model(arm).to(device);model.load_state_dict(bests[arm]["model"],strict=True)
                    comparisons[arm]=b.evaluate(model,loader(items,arm),device)
                aggs={k:b.aggregate(v) for k,v in comparisons.items()}
                if not args.smoke:
                    for k,v in review["paired_results"][y].items():
                        p.require(abs(aggs[k]["all"]["rmse"]-v["all"]["rmse"])<=5e-5,"6b.1 baseline reproduction differs: "+y+" "+k)
                report["paired_results"][y]=aggs
                report["paired_contrasts"][y]={
                    a:{ref:exp.contrast(comparisons[a],comparisons[ref]) for ref in
                       ("no_prior","prior_input","expanded_direct_unet","periodic_interpolation","ovation_residual_interpolation") if ref!=a}
                    for a in ARMS}
                for name,rows in comparisons.items():
                    for r in rows:mf.write(json.dumps(dict(year=y,method=name,**r),allow_nan=False)+"\n")
                report["full_validation"][y]={}
                for arm in (*ARMS,"expanded_direct_unet"):
                    if arm=="expanded_direct_unet":rows=b.evaluate(frozen,exp.loader([a[:5] for a in va[y]]),device)
                    else:
                        model=Model(arm).to(device);model.load_state_dict(bests[arm]["model"],strict=True)
                        rows=b.evaluate(model,loader(va[y],arm),device)
                    report["full_validation"][y][arm]=b.aggregate(rows)
                    for r in rows:vf.write(json.dumps(dict(year=y,method=arm,**r),allow_nan=False)+"\n")
                p.write_json(dest,report)
        report["status"]="smoke_complete" if args.smoke else "paired_training_complete"
    except Exception as exc:
        import traceback
        report["status"]="blocked";report["errors"].append(type(exc).__name__+": "+str(exc));report["traceback"]=traceback.format_exc()
    finally:p.write_json(dest,report)
    print("Return only:",dest,report["status"],flush=True)
    if report["status"]=="blocked":raise SystemExit(2)

if __name__=="__main__":main()
