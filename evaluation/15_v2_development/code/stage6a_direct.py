#!/usr/bin/env python3
# 实测域直接重建基准
# 方法　在几何留出扇区评估确定性 U-Net，与周期线性及最近邻插值比较。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage6a_direct.py

"""Stage 6a: first genuine observed-domain deterministic U-Net.
Reads only the frozen 2006/2007 QC corpus. No solar/prior input.
One geometry-only random sector/acquisition/epoch; fixed validation masks.
Compare periodic linear+nearest interpolation on a time-stratified
development validation subset; full validation model scores at best epoch.
Also repair OVATION priors in a separate directory, never rewrite the corpus.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage6a_direct.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
import stage5b_prepare as p
import corpus_identity as identity

DATA_SHA="fd53b43fbbac46df0ac206d6eb04d1e63e9908f2c471a4faa1f52a3ae50133f0"
MANIFEST_SHA="46f290887f2af957c46a1755fe8e8c3b023e0a665686c1dc348202df5426278e"
EXPECTED={"train":4465,"validation":4943}
SEED=20261212
WIDTHS=(1,2,4)
BAND=(p.LAT>=60)&(p.LAT<=80)
CENTERS=np.arange(0,24,.5)
REGIONS=np.array([((p.MLT[None,:]-CENTERS[:,None]+12)%24-12>=-w/2)&
                  ((p.MLT[None,:]-CENTERS[:,None]+12)%24-12<w/2) for w in WIDTHS])
COORDS=np.stack(np.broadcast_arrays((p.LAT[:,None]-70)/20,
    np.sin(2*np.pi*p.MLT[None,:]/24),np.cos(2*np.pi*p.MLT[None,:]/24))).astype(np.float32)

def load_manifest(root,report):
    rows=identity.load_checked_rows(root,report)
    splits={k:[] for k in EXPECTED}
    for r in rows:
        if r.get("npz"):splits[r["role"]].append(r)
    for role in splits:
        splits[role].sort(key=lambda r:(r["start"],r["case"]))
        p.require(len(splits[role])==report["manifest_identity"]["retained_prepared"][role],"Retained prepared count differs")
    return rows,splits

def options(s):
    counts=np.einsum("wcm,m->wc",REGIONS.astype(np.int32),s[BAND].sum(axis=0))
    areas=REGIONS.sum(axis=-1)*BAND.sum()
    return (counts>=20)&(counts>=.5*areas)&(s.sum()-counts>=20)

def check_sample(root,r):
    file=root/r["npz"]
    p.require(p.sha(file)==r["npz_sha256"],"NPZ SHA mismatch "+r["case"])
    with np.load(file,allow_pickle=False) as z:
        g=z["flux"].astype(np.float32);s=z["observed"].astype(bool);q=z["holdout"].astype(bool)
        p.require(g.shape==s.shape==(80,96) and q.shape==(3,80,96),"Shape")
        p.require(np.array_equal(z["mlat"],p.LAT) and np.array_equal(z["mlt"],p.MLT),"Coordinates")
        p.require(np.array_equal(z["native_count"]>0,s) and np.isfinite(g[s]).all() and
                  (g[s]>=0).all() and np.isnan(g[~s]).all(),"Support/flux")
        p.require(not (q&~s).any() and list(q.sum(axis=(1,2)))==r["mask_target_counts"],"Holdout integrity")
        opt=options(s)
        p.require(np.array_equal(opt.any(axis=1),q.any(axis=(1,2))),"Geometry availability mismatch")
        for i in range(3):
            if q[i].any():
                ctr=float(z["holdout_centers_h"][i]);j=int(round(ctr*2))
                p.require(0<=j<48 and opt[i,j] and np.array_equal(q[i],s&BAND[:,None]&REGIONS[i,j][None,:]),"Fixed mask geometry")
    return (r,np.where(s,g,0).astype(np.float32),s,q,opt)

def inputs(g,s,q):
    k=s&~q
    x=np.concatenate([np.log1p(np.where(k,g,0))[None],k.astype(np.float32)[None],COORDS],axis=0)
    return x.astype(np.float32),k

class Samples(Dataset):
    def __init__(self,items,training=False):
        self.items=items;self.training=training;self.epoch=0
        self.index=[(i,j) for i,(_,_,_,q,_) in enumerate(items) for j in range(3) if q[j].any()] if not training else None
    def __len__(self):return len(self.items) if self.training else len(self.index)
    def __getitem__(self,idx):
        if self.training:
            r,g,s,qs,opt=self.items[idx]
            seed=int.from_bytes(hashlib.sha256(f"{SEED}:{self.epoch}:{r['case']}".encode()).digest()[:8],"little")
            rng=np.random.default_rng(seed)
            w=int(rng.choice(np.flatnonzero(opt.any(axis=1))))
            j=int(rng.choice(np.flatnonzero(opt[w])))
            q=s&BAND[:,None]&REGIONS[w,j][None,:]
        else:
            i,w=self.index[idx];r,g,s,qs,opt=self.items[i];q=qs[w]
        x,k=inputs(g,s,q)
        return x,g[None],q[None],r["case"],w

class WrapConv(nn.Module):
    def __init__(self,a,b):
        super().__init__();self.conv=nn.Conv2d(a,b,3,padding=(1,0),bias=False)
    def forward(self,x):return self.conv(torch.cat([x[...,-1:],x,x[...,:1]],dim=-1))

def block(a,b):
    return nn.Sequential(WrapConv(a,b),nn.GroupNorm(8,b),nn.SiLU(),
                         WrapConv(b,b),nn.GroupNorm(8,b),nn.SiLU())

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.ModuleList([block(5,32),block(32,64),block(64,128)])
        self.mid=block(128,256)
        self.dec=nn.ModuleList([block(384,128),block(192,64),block(96,32)])
        self.head=nn.Conv2d(32,1,1)
        nn.init.normal_(self.head.weight,std=.01);nn.init.constant_(self.head.bias,-3.)
    def forward(self,x):
        skip=[]
        for layer in self.enc:
            x=layer(x);skip.append(x);x=F.avg_pool2d(x,2)
        x=self.mid(x)
        for layer,s in zip(self.dec,reversed(skip)):
            x=layer(torch.cat([F.interpolate(x,size=s.shape[-2:],mode="nearest"),s],1))
        return F.softplus(self.head(x))

def loss_fn(z,y,q):
    # Outside-support targets have been set to zero only for numerical safety,
    # never included in the loss. Per-acquisition target means.
    error=(z-torch.log1p(y)).square()*q.to(z.dtype)
    return (error.sum((1,2,3))/q.sum((1,2,3))).mean()

def metrics(pred,truth,q):
    a=pred[q].astype(np.float64);b=truth[q].astype(np.float64);e=a-b
    p.require(np.isfinite(a).all() and (a>=0).all() and len(a)>0,"Invalid prediction")
    strong=b>=1
    # Within-target adjacent pairs only; include the periodic MLT seam.
    e_lat=q[1:]&q[:-1];e_mlt=q&np.roll(q,-1,axis=1)
    dp=np.concatenate([(pred[1:]-pred[:-1])[e_lat],(np.roll(pred,-1,axis=1)-pred)[e_mlt]])
    dt=np.concatenate([(truth[1:]-truth[:-1])[e_lat],(np.roll(truth,-1,axis=1)-truth)[e_mlt]])
    edge_mae=float(np.mean(np.abs(dp-dt))) if len(dt) else None
    edge_ratio=float(np.mean(np.abs(dp))/np.mean(np.abs(dt))) if len(dt) and np.mean(np.abs(dt))>0 else None
    return {"rmse":float(np.sqrt(np.mean(e**2))),"mae":float(np.abs(e).mean()),
            "bias":float(e.mean()),"peak_abs_error":float(abs(a.max()-b.max())),
            "peak_ratio":float(a.max()/b.max()) if b.max()>0 else None,
            "strong_rmse":float(np.sqrt(np.mean(e[strong]**2))) if strong.any() else None,
            "edge_mae":edge_mae,"edge_ratio":edge_ratio,"edge_n":len(dt),
            "n":len(a),"strong_n":int(strong.sum())}

def aggregate(rows):
    # Equal acquisition weights: average available widths within each case,
    # then average case means. Width-specific rows reported separately.
    out={}
    for width in ("all",0,1,2):
        rr=[r for r in rows if width=="all" or r["width"]==width]
        cases=defaultdict(list)
        for r in rr:cases[r["case"]].append(r)
        result={"acquisitions":len(cases),"sectors":len(rr)}
        for k in ("rmse","mae","bias","peak_abs_error","peak_ratio","strong_rmse","edge_mae","edge_ratio"):
            means=[np.mean([a[k] for a in aa if a[k] is not None]) for aa in cases.values() if any(a[k] is not None for a in aa)]
            result[k]=float(np.mean(means)) if means else None
            result[k+"_eligible_acquisitions"]=len(means)
        out[str(width if width=="all" else WIDTHS[width])]=result
    return out

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval();rows=[]
    for x,y,q,cases,width in loader:
        z=model(x.to(device)).cpu().numpy().astype(np.float64)
        g=np.expm1(z)
        for i,case in enumerate(cases):
            rows.append(dict(case=case,width=int(width[i]),**metrics(g[i,0],y[i,0].numpy(),q[i,0].numpy())))
    return rows

def interpolation(g,s,q):
    from scipy.interpolate import griddata
    k=s&~q
    xy=np.argwhere(k).astype(float);v=g[k]
    target=np.argwhere(q).astype(float)
    # Periodic grid-index geometry, identical for every validation method.
    a=np.concatenate([xy+[0,-96],xy,xy+[0,96]])
    b=np.tile(v,3)
    try:z=griddata(a,b,target,method="linear")
    except Exception as exc:
        from scipy.spatial import QhullError
        if not isinstance(exc,QhullError):raise
        z=np.full(len(target),np.nan)
    bad=~np.isfinite(z)
    if bad.any():z[bad]=griddata(a,b,target[bad],method="nearest")
    pred=np.zeros_like(g);pred[q]=np.maximum(z,0)
    return pred

def val_subset(items,n=24):
    by=defaultdict(list)
    for item in items:
        if item[3].any(axis=(1,2)).all():by[item[0]["month"]].append(item)
    p.require(len(by)==12,"Validation months missing")
    chosen=[]
    for month,rows in sorted(by.items()):
        # Fixed evenly spaced ordinal acquisitions, selected only by time/geometry.
        p.require(len(rows)>=n,"Too few validation acquisitions "+month)
        chosen.extend(rows[int((i+.5)*len(rows)/n)] for i in range(n))
    return chosen

def baselines(items):
    rows={"zero":[],"periodic_interpolation":[]}
    for r,g,s,qs,_ in items:
        for w,q in enumerate(qs):
            if not q.any():continue
            for method,pred in (("zero",np.zeros_like(g)),("periodic_interpolation",interpolation(g,s,q))):
                rows[method].append(dict(case=r["case"],width=w,**metrics(pred,g,q)))
    return rows

def self_test():
    identity.self_test()
    torch.set_num_threads(2);torch.manual_seed(SEED)
    s=np.ones((80,96),bool);g=np.arange(7680,dtype=np.float32).reshape(80,96)/100
    q=p.holdouts(s,"test")[0][2]
    x,k=inputs(g,s,q);altered=g.copy();altered[q]=1e8
    assert np.array_equal(x,inputs(altered,s,q)[0])
    m=UNet();z=m(torch.from_numpy(x[None]))
    assert z.shape==(1,1,80,96) and torch.isfinite(z).all() and (z>=0).all()
    y=torch.from_numpy(g[None,None]);qt=torch.from_numpy(q[None,None])
    l=loss_fn(z,y,qt);l.backward()
    assert all(a.grad is not None and torch.isfinite(a.grad).all() for a in m.parameters())
    y2=y.clone();y2[~qt]=1e6
    assert torch.equal(loss_fn(z,y,qt),loss_fn(z,y2,qt))
    assert options(s).all()
    a=interpolation(np.ones_like(g),s,q);assert np.allclose(a[q],1)
    print("6a CPU mask, hidden-target invariance, periodic U-Net forward/backward, masked loss and interpolation PASS")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--data-root",type=Path,default=p.OUT/"5b_full_qc")
    ap.add_argument("--output-root",type=Path)
    ap.add_argument("--prior-report",type=Path,default=p.OUT/"5b_prior_repair_v2/prior_repair_summary.json")
    ap.add_argument("--device",default="npu:0")
    ap.add_argument("--epochs",type=int,default=100)
    ap.add_argument("--min-epochs",type=int,default=40)
    ap.add_argument("--patience",type=int,default=20)
    ap.add_argument("--lr-patience",type=int,default=8)
    ap.add_argument("--batch-size",type=int,default=16)
    ap.add_argument("--smoke",action="store_true",help="Small separate run; never use smoke results as model evidence")
    args=ap.parse_args()
    if args.self_test:self_test();return
    p.require(args.epochs>=1 and args.batch_size>=1 and args.min_epochs>=1 and args.patience>=1 and args.lr_patience>=1,"Bad training arguments")
    out=(args.output_root or p.OUT/("stage6a_smoke_v2" if args.smoke else "stage6a_direct_v2")).resolve()
    p.require(p.ROOT not in out.parents and out!=p.ROOT and not out.exists(),"Use new external output directory")
    out.mkdir(parents=True)
    dest=out/"stage6a_summary.json"
    report={"stage":"6a","status":"running","smoke":args.smoke,"seed":SEED,
        "script_sha256":p.sha(Path(__file__)),"corpus_summary_sha256":DATA_SHA,"manifest_sha256":MANIFEST_SHA,
        "device":args.device,"epochs":args.epochs,"batch_size":args.batch_size,
        "representation":"log1p(F / (1 erg cm^-2 s^-1)); no fitted scaler or flux cap",
        "loss":"acquisition-equal masked log-space MSE on Q only",
        "inputs":["log1p observed K flux","K mask","scaled MLAT","sin MLT","cos MLT"],
        "reserved_years_opened":False,"prior_or_solar_input":False,"history":[],"errors":[]}
    try:
        random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
        torch.set_num_threads(4)
        if args.device.startswith("npu"):
            import torch_npu
            torch.npu.set_device(args.device);torch.npu.manual_seed_all(SEED)
        elif args.device.startswith("cuda"):
            torch.cuda.set_device(args.device);torch.cuda.manual_seed_all(SEED)
        device=torch.device(args.device)
        rows,splits=load_manifest(args.data_root,report)
        report["manifest_guard_sha256"]=p.sha(Path(identity.__file__))
        p.write_json(dest,report)
        # Full SHA and geometry verification once; RAM cache avoids repeated
        # decompress/IO each epoch; do not load solar/prior arrays.
        if args.smoke:splits={k:v[:8] for k,v in splits.items()}
        tr=[check_sample(args.data_root,r) for r in splits["train"]]
        va=[check_sample(args.data_root,r) for r in splits["validation"]]
        sel=va if args.smoke else val_subset(va)
        report["data_counts"]={"train":len(tr),"validation":len(va),"selection_acquisitions":len(sel)}
        # Additional-year availability only, no flux or reserved-year directory contents opened.
        try:
            report["additional_year_directory_inventory"]={d.name:sum(1 for file in d.rglob("*.nc") if "edr-aurora" in file.name.lower()) for d in sorted(p.EDR.iterdir()) if d.is_dir() and d.name.isdigit() and (2003<=int(d.name)<=2004 or 2010<=int(d.name)<=2026)}
        except OSError as exc:report["additional_year_inventory_warning"]=str(exc)
        report["selection_case_ids"]=[a[0]["case"] for a in sel]
        report["prior_failure_histogram"]=dict(Counter(r.get("prior_error","unrecorded") for r in rows if r.get("prior_status")=="prior_failed"))
        if args.prior_report.is_file():
            prior=json.loads(args.prior_report.read_text())
            p.require(prior["corpus_summary_sha256"]==DATA_SHA and prior["manifest_sha256"]==MANIFEST_SHA,"Prior repair report refers to another corpus")
            report["prior_repair"]=prior
        else:report["prior_repair"]={"status":"report_not_present"} 
        # Train-only descriptive log transform statistics; not used to tune.
        n=sum(int(a[2].sum()) for a in tr);sm=sum(float(np.log1p(a[1][a[2]]).astype(np.float64).sum()) for a in tr)
        report["train_log_mean"]=sm/n
        train=Samples(tr,True);valid=Samples(sel)
        gen=torch.Generator().manual_seed(SEED)
        tl=DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=0,generator=gen)
        vl=DataLoader(valid,batch_size=args.batch_size,shuffle=False,num_workers=0)
        model=UNet().to(device);report["parameters"]=sum(a.numel() for a in model.parameters())
        opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
        report["optimizer"]="AdamW lr=0.0003 wd=0.0001, clip_grad_norm=1, float32"
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.5,
            patience=args.lr_patience,threshold=.001,threshold_mode="rel",min_lr=1e-6)
        report["training_policy"]={"max_epochs":args.epochs,"min_epochs":min(args.min_epochs,args.epochs),
            "early_stop_patience":args.patience,"relative_improvement_threshold":.001,
            "lr_plateau_patience":args.lr_patience,"lr_factor":.5,"min_lr":1e-6,
            "checkpoint_selection":"lowest exact validation physical RMSE"}
        best=float("inf");progress_best=float("inf");stale=0;updates=0;presentations=0
        epochs=1 if args.smoke else args.epochs
        report["stop_reason"]="max_epochs"
        for epoch in range(epochs):
            train.epoch=epoch;model.train();total=0.;count=0
            for x,y,q,_,_ in tl:
                x=x.to(device);y=y.to(device);q=q.to(device)
                opt.zero_grad(set_to_none=True)
                l=loss_fn(model(x),y,q)
                p.require(bool(torch.isfinite(l).item()),"Nonfinite loss")
                l.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                p.require(bool(torch.isfinite(norm).item()),"Nonfinite gradient")
                opt.step();total+=float(l.item())*len(x);count+=len(x);updates+=1;presentations+=len(x)
            scores=aggregate(evaluate(model,vl,device));score=scores["all"]["rmse"]
            p.require(score is not None and math.isfinite(score),"Invalid validation RMSE")
            lr_used=float(opt.param_groups[0]["lr"]);scheduler.step(score)
            if score<progress_best*(1-.001):progress_best=score;stale=0
            else:stale+=1
            rec={"epoch":epoch+1,"train_log_mse":total/count,"validation":scores,"lr":lr_used,"next_lr":float(opt.param_groups[0]["lr"]),"epochs_since_meaningful_improvement":stale}
            report["completed_epochs"]=epoch+1;report["optimizer_updates"]=updates;report["sample_presentations"]=presentations
            report["history"].append(rec)
            ckpt={"model":{k:v.detach().cpu() for k,v in model.state_dict().items()},"epoch":epoch+1,"validation_rmse":score}
            torch.save(ckpt,out/"last.pth")
            if score<best:
                best=score;report["best_epoch"]=epoch+1;torch.save(ckpt,out/"best.pth")
            p.write_json(dest,report)
            print(f"epoch {epoch+1}/{epochs} train log MSE={total/count:.6f} val physical RMSE={score:.6f} lr={lr_used:.2e}",flush=True)
            if not args.smoke and epoch+1>=min(args.min_epochs,args.epochs) and stale>=args.patience:
                report["stop_reason"]="validation_plateau";break
        # Only load our own tensor checkpoint.
        ckpt=torch.load(out/"best.pth",map_location="cpu",weights_only=True)
        model.load_state_dict(ckpt["model"],strict=True)
        pred=evaluate(model,vl,device)
        comparison=baselines(sel);comparison["direct_unet"]=pred
        report["paired_selection_results"]={k:aggregate(v) for k,v in comparison.items()}
        ref={(r["case"],r["width"]):r["rmse"] for r in comparison["periodic_interpolation"]}
        pairs=defaultdict(list)
        for r in pred:pairs[r["case"]].append(r["rmse"]-ref[(r["case"],r["width"])])
        delta=np.array([np.mean(v) for v in pairs.values()])
        rng=np.random.default_rng(SEED)
        ci=np.quantile(delta[rng.integers(0,len(delta),size=(5000,len(delta)))].mean(axis=1),[.025,.975])
        report["paired_direct_minus_interpolation"]={"mean_rmse_difference":float(delta.mean()),
             "acquisition_wins":int((delta<0).sum()),"acquisitions":len(delta),
             "descriptive_acquisition_bootstrap_95pct":ci.tolist(),
             "note":"Validation also used for epoch selection; not independent or storm-cluster inference."}
        with (out/"selection_per_sector.jsonl").open("w") as f:
            for method,records in comparison.items():
                for r in records:f.write(json.dumps(dict(method=method,**r),allow_nan=False)+"\n")
        all_val=evaluate(model,DataLoader(Samples(va),batch_size=args.batch_size,num_workers=0),device)
        report["full_validation_model_only"]=aggregate(all_val)
        with (out/"validation_per_sector.jsonl").open("w") as f:
            for r in all_val:f.write(json.dumps(r,allow_nan=False)+"\n")
        report["checkpoint_sha256"]=p.sha(out/"best.pth")
        report["status"]="smoke_complete" if args.smoke else "direct_complete"
    except Exception as e:
        import traceback
        report["status"]="blocked";report["errors"].append(type(e).__name__+": "+str(e));report["traceback"]=traceback.format_exc()
    finally:p.write_json(dest,report)
    print("Return only:",dest,report["status"])
    if report["status"]=="blocked":raise SystemExit(2)

if __name__=="__main__":main()
