#!/usr/bin/env python3
# 太阳风 FiLM 条件效应
# 方法　在相同开发集和热启动下改变太阳风条件，比较验证扇区误差。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage8_film.py

"""Stage 8: matched warm-start FiLM solar-wind experiment, development only."""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage8_film.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader,Subset
import stage5b_prepare as p
import stage6a_direct as b
import stage6a_train_expanded as exp
import stage7_loss_ablation as loss7
import corpus_identity as identity

REPORT_SHA="5074c7f1673ef3d8eb0555ff77a5c479c4f62cc5902f4a69ba48bb2a84a68116"
CKPT_SHA="2a01ba3a8213059ed0bee3608158c05ce846efaa7843fed071350bc317ddf561"
ARMS=("constant_control","film_solar")
BS=16
SEED=b.SEED
OFFSET=128
EXPECTED={"2006":3112,"2007":3344,"2010":2718,"2011":2523,"2012":2616,"2013":2483,"2014":2359,"2015":2398}

class Model(b.UNet):
    def __init__(self):
        super().__init__()
        self.film=nn.Sequential(nn.Linear(5,64),nn.SiLU(),nn.Linear(64,512))
        nn.init.zeros_(self.film[-1].weight);nn.init.zeros_(self.film[-1].bias)
    def forward(self,x,solar):
        skip=[]
        for layer in self.enc:
            x=layer(x);skip.append(x);x=F.avg_pool2d(x,2)
        x=self.mid(x)
        gain,shift=self.film(solar).chunk(2,dim=1)
        x=x*(1+gain[:,:,None,None])+shift[:,:,None,None]
        for layer,s in zip(self.dec,reversed(skip)):
            x=layer(torch.cat([F.interpolate(x,size=s.shape[-2:],mode="nearest"),s],1))
        return F.softplus(self.head(x))

class Samples(Dataset):
    def __init__(self,items,solar,training=False):
        self.base=b.Samples(items,training)
        self.solar=solar
    def __len__(self):return len(self.base)
    def __getitem__(self,i):
        x,y,q,case,w=self.base[i]
        return x,y,q,self.solar[case],case,w

def seed_all(device):
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    if device.startswith("npu"):torch.npu.manual_seed_all(SEED)
    elif device.startswith("cuda"):torch.cuda.manual_seed_all(SEED)

def standardize(raw,ids):
    a=np.stack([raw[k] for k in ids]).astype(np.float64)
    mean=a.mean(0);std=a.std(0)
    p.require(np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all(),"Invalid solar training scale")
    normalized={k:((v-mean)/std).astype(np.float32) for k,v in raw.items()}
    p.require(all(np.isfinite(v).all() for v in normalized.values()),"Invalid normalized solar vector")
    return normalized,mean,std

def conditions(items,solar,mode):
    ids=[a[0]["case"] for a in items]
    if mode=="constant":return {k:np.zeros(5,np.float32) for k in ids}
    if mode=="true":return {k:solar[k] for k in ids}
    # Fixed within-year cyclic derangement of chronological acquisitions.
    # All widths of one case receive the same other case's condition.
    p.require(len(ids)>1 and len(ids)==len(set(ids)),"Invalid permutation cohort")
    shift=len(ids)//2
    return {k:solar[ids[(i+shift)%len(ids)]] for i,k in enumerate(ids)}

def loader(items,solar,mode):
    return DataLoader(Samples(items,conditions(items,solar,mode)),batch_size=BS,shuffle=False,num_workers=0)

@torch.no_grad()
def evaluate(model,ld,device):
    model.eval();rows=[]
    for x,y,q,s,cases,width in ld:
        z=model(x.to(device),s.to(device)).cpu().numpy().astype(np.float64)
        g=np.expm1(z)
        for i,case in enumerate(cases):
            rows.append(dict(case=case,width=int(width[i]),**b.metrics(g[i,0],y[i,0].numpy(),q[i,0].numpy())))
    return rows

def self_test():
    loss7.self_test()
    torch.set_num_threads(2);seed_all("cpu")
    base=b.UNet();model=Model()
    missing,unexpected=model.load_state_dict(base.state_dict(),strict=False)
    assert set(missing)=={"film.0.weight","film.0.bias","film.2.weight","film.2.bias"} and not unexpected
    x=torch.randn(2,5,80,96);s=torch.randn(2,5)
    assert torch.equal(base(x),model(x,s))
    assert torch.equal(model(x,s),model(x,s+10))
    model(x,s).mean().backward()
    assert model.film[-1].weight.grad.abs().sum()>0
    with torch.no_grad():model.film[-1].weight.fill_(.01)
    assert not torch.equal(model(x,s),model(x,s+10))
    raw={str(i):np.arange(5,dtype=np.float32)+i for i in range(4)}
    norm,mu,sd=standardize(raw,["0","1","2"])
    assert np.allclose(mu,np.arange(5)+1)
    items=[({"case":k},) for k in raw]
    perm=conditions(items,norm,"permuted")
    assert all(not np.array_equal(perm[k],norm[k]) for k in raw)
    assert all((v==0).all() for v in conditions(items,norm,"constant").values())
    print("Stage 8 CPU identity initialization, FiLM gradients, training-only scaling and derangement PASS")

def load_data(args,report,review):
    _,old=b.load_manifest(args.data_root,report);new=exp.load_expanded(args.expanded_root)
    refs=[(args.data_root,r) for role in old for r in old[role] if r["solar_status"]=="raw_complete"]+[
        (args.expanded_root,r) for r in new if r["solar_status"]=="raw_complete"]
    p.require(Counter(r["month"][:4] for _,r in refs)==Counter(EXPECTED)
              and len({r["case"] for _,r in refs})==len(refs)==21553,"Paired cohort changed")
    tr=[(root,r) for root,r in refs if r["role"]=="train"]
    vr={y:[(root,r) for root,r in refs if r["role"]=="validation" and r["month"].startswith(y)] for y in ("2007","2015")}
    if args.smoke:tr=tr[:4]+tr[-4:];vr={y:v[:8] for y,v in vr.items()}
    raw={}
    def load(rows,training,label):
        items=[]
        for i,(root,r) in enumerate(rows,1):
            a=exp.compact(root,r,training)
            with np.load(root/r["npz"],allow_pickle=False) as z:
                v=z["solar"].astype(np.float32)
            p.require(v.shape==(5,) and np.isfinite(v).all(),"Invalid solar vector")
            raw[r["case"]]=v
            items.append(a)
            if i%2000==0 or i==len(rows):print("Verified",label,i,len(rows),flush=True)
        return sorted(items,key=lambda a:(a[0]["start"],a[0]["case"]))
    train=load(tr,True,"train");val={y:load(v,False,y) for y,v in vr.items()}
    sel={}
    for y,v in val.items():
        if args.smoke:sel[y]=v
        else:
            index={a[0]["case"]:a for a in v}
            sel[y]=[index[k] for k in review["paired_reference_case_ids"][y]]
            p.require(len(sel[y])==288 and len({a[0]["case"] for a in sel[y]})==288
                      and all(a[3].any(axis=(1,2)).all() for a in sel[y]),"Selection geometry changed")
    solar,mu,sd=standardize(raw,[a[0]["case"] for a in train])
    report["solar_scaler"]={"fields":["BX_GSE","BY_GSM","BZ_GSM","flow_speed","Pressure"],
        "units":["nT","nT","nT","km/s","nPa"],"mean":mu.tolist(),"population_std":sd.tolist(),
        "fit":"paired training only; no clipping", "training_count":len(train)}
    report["data_counts"]={"train":len(train),"validation":{y:len(v) for y,v in val.items()}}
    report["selection_case_ids"]={y:[a[0]["case"] for a in v] for y,v in sel.items()}
    return train,val,sel,solar

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true");ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--resume",action="store_true");ap.add_argument("--device",default="npu:0")
    ap.add_argument("--epochs",type=int,default=20)
    ap.add_argument("--data-root",type=Path,default=p.OUT/"5b_full_qc")
    ap.add_argument("--expanded-root",type=Path,default=p.OUT/"6a_expanded_corpus")
    ap.add_argument("--stage7-result",type=Path,default=p.OUT/"stage7_loss_train/stage7_loss_summary.json")
    ap.add_argument("--output-root",type=Path)
    args=ap.parse_args()
    if args.self_test:self_test();return
    p.require(args.epochs>=1,"Positive epoch budget")
    out=(args.output_root or p.OUT/("stage8_film_smoke" if args.smoke else "stage8_film_train")).resolve()
    roots=[p.ROOT,args.data_root.resolve(),args.expanded_root.resolve(),args.stage7_result.parent.resolve()]
    p.require(all(out!=r and r not in out.parents and out not in r.parents for r in roots),"Use independent output directory")
    if args.resume:p.require(out.is_dir(),"No run directory")
    else:out.mkdir(parents=True,exist_ok=False)
    import fcntl
    lock=(out/"run.lock").open("a");fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    dest=out/"stage8_film_summary.json"
    config={"script_sha256":p.sha(Path(__file__)),
        "helpers":{m.__name__:p.sha(Path(m.__file__)) for m in (p,b,exp,identity,loss7)},
        "stage7_report_sha256":REPORT_SHA,"initial_checkpoint_sha256":CKPT_SHA,
        "data_root":str(args.data_root.resolve()),"expanded_root":str(args.expanded_root.resolve()),
        "stage7_result":str(args.stage7_result.resolve()),"device":args.device,"epochs":args.epochs,"smoke":args.smoke}
    report={"stage":"8","status":"running","config":config,"reserved_years_opened":False,"seed":SEED,"batch_size":BS,
        "policy":{"arms":list(ARMS),"warm_start":"C1 structure epoch 11; identical FiLM weights, identity at initialization",
                  "control":"same trainable FiLM MLP, standardized input always zero (constant affine)",
                  "condition":"five contemporaneous acquisition-mean OMNI variables; not forecasting",
                  "loss":"C1 log-MSE + fixed physical Huber weight; no edge loss",
                  "optimizer":"AdamW lr5e-5 wd1e-4, cosine eta_min1e-6, FP32, clip1",
                  "selection":"lowest equal-year paired validation RMSE",
                  "inference_ablation":"true, zero standardized vector, fixed within-year half-cohort cyclic permutation; diagnostic distribution shift"},
        "arms":{},"errors":[]}
    if args.resume:
        old=json.loads(dest.read_text());p.require(old["config"]==config,"Resume configuration differs; old report preserved")
        report=old.copy();report["errors"]=[];report["status"]="running";report.pop("traceback",None)
    try:
        ckpt=args.stage7_result.parent/"C1/best_structure.pth"
        p.require(p.sha(args.stage7_result)==REPORT_SHA and p.sha(ckpt)==CKPT_SHA,"Stage7 evidence fingerprint differs")
        review=json.loads(args.stage7_result.read_text())
        p.require(review["status"]=="loss_ablation_complete" and not review["errors"] and review["reserved_years_opened"] is False,"Stage7 gate")
        p.require(config["helpers"][loss7.__name__]==review["config"]["script_sha256"],"Stage7 helper changed")
        for m in (p,b,exp,identity):p.require(config["helpers"][m.__name__]==review["config"]["helpers"][m.__name__],"Frozen helper changed")
        wf=review["calibration"]["weights"]["physical"]["weight"]
        p.require(0<wf<=1 and math.isfinite(wf),"Invalid physical weight")
        report["physical_weight"]=wf;p.write_json(dest,report)
        tr,va,sel,solar=load_data(args,report,review)
        torch.set_num_threads(4)
        if args.device.startswith("npu"):
            import torch_npu
            torch.npu.set_device(args.device)
        elif args.device.startswith("cuda"):torch.cuda.set_device(args.device)
        device=torch.device(args.device);seed_all(args.device)
        initial=torch.load(ckpt,map_location="cpu",weights_only=True)
        frozen=b.UNet().to(device);frozen.load_state_dict(initial["model"],strict=True)
        report["frozen_C1"]={y:b.aggregate(b.evaluate(frozen,exp.loader(v),device)) for y,v in sel.items()}
        if not args.smoke:
            for y in sel:
                p.require(abs(report["frozen_C1"][y]["all"]["rmse"]-review["paired_results"][y]["C1_structure"]["all"]["rmse"])<=5e-5,"C1 reference reproduction differs")
        epochs=1 if args.smoke else args.epochs
        bests={}
        for arm in ARMS:
            folder=out/arm;folder.mkdir(exist_ok=args.resume);statefile=folder/"training_state.pth"
            mode="constant" if arm=="constant_control" else "true"
            seed_all(args.device);model=Model().to(device)
            missing,unexpected=model.load_state_dict(initial["model"],strict=False)
            p.require(set(missing)=={"film.0.weight","film.0.bias","film.2.weight","film.2.bias"} and not unexpected,"Warm start mismatch")
            train=Samples(tr,conditions(tr,solar,mode),True)
            loaders={y:loader(v,solar,mode) for y,v in sel.items()}
            opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=1e-4)
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-6)
            history=[];best=None;done=updates=presentations=0
            if args.resume and statefile.is_file():
                state=torch.load(statefile,map_location="cpu",weights_only=True)
                p.require(state["config"]==config and state["arm"]==arm and state["scaler"]==report["solar_scaler"],"Resume state mismatch")
                model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"]);sch.load_state_dict(state["scheduler"])
                history=state["history"];best=state["best"];done=state["done"];updates=state["updates"];presentations=state["presentations"]
            for i in range(done,epochs):
                train.base.epoch=OFFSET+i;model.train();total=0.;count=0
                order=exp.sample_indices(len(tr),len(tr),8,i)
                lr=float(opt.param_groups[0]["lr"])
                for x,y,q,s,_,_ in DataLoader(Subset(train,order),batch_size=BS,shuffle=False,num_workers=0):
                    x=x.to(device);y=y.to(device);q=q.to(device);s=s.to(device)
                    opt.zero_grad(set_to_none=True)
                    z=model(x,s);l,ph,_=loss7.components(z,y,q,x[:,1:2].bool());loss=l+wf*ph
                    p.require(bool(torch.isfinite(loss).item()),"Nonfinite loss")
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    p.require(bool(torch.isfinite(norm).item()),"Nonfinite gradient")
                    opt.step();updates+=1;presentations+=len(x);count+=len(x);total+=float(loss.item())*len(x)
                val={y:b.aggregate(evaluate(model,ld,device)) for y,ld in loaders.items()}
                score=exp.composite(val);p.require(math.isfinite(score),"Nonfinite validation")
                sch.step();done=i+1
                if best is None or score<best["selection_rmse"]:best=exp.snapshot(model,arm,done,updates,score)
                history.append(dict(epoch=done,updates=updates,presentations=presentations,train_loss=total/count,
                    validation=val,balanced_rmse=score,lr=lr,next_lr=float(opt.param_groups[0]["lr"])))
                exp.atomic_save(dict(config=config,arm=arm,scaler=report["solar_scaler"],done=done,updates=updates,
                    presentations=presentations,history=history,best=best,model=exp.cpu_tree(model.state_dict()),
                    optimizer=exp.cpu_tree(opt.state_dict()),scheduler=sch.state_dict()),statefile)
                report["arms"][arm]=dict(history=history,completed_epochs=done,updates=updates,presentations=presentations,
                    best_epoch=best["index"],best_rmse=best["selection_rmse"])
                p.write_json(dest,report)
                print(arm,f"epoch {done}/{epochs} updates={updates} RMSE={score:.6f} loss={total/count:.6f}",flush=True)
            p.require(done==epochs and updates==epochs*math.ceil(len(tr)/BS) and presentations==epochs*len(tr),"Budget mismatch")
            exp.atomic_save(best,folder/"best.pth");bests[arm]=best
            report["arms"][arm]=dict(history=history,completed_epochs=done,updates=updates,presentations=presentations,
                best_epoch=best["index"],best_rmse=best["selection_rmse"],parameters=sum(v.numel() for v in model.parameters()),
                checkpoint_sha256=p.sha(folder/"best.pth"))
            p.write_json(dest,report)
        report["paired_results"]={};report["full_validation"]={};report["contrasts"]={}
        with (out/"selection_per_sector.jsonl").open("w") as mf,(out/"full_validation_per_sector.jsonl").open("w") as vf:
            for cohort,items_by_year,stream in (("paired_results",sel,mf),("full_validation",va,vf)):
                for y,items in items_by_year.items():
                    rows={"frozen_C1":b.evaluate(frozen,exp.loader(items),device)}
                    model=Model().to(device);model.load_state_dict(bests["constant_control"]["model"],strict=True)
                    rows["constant_control"]=evaluate(model,loader(items,solar,"constant"),device)
                    model.load_state_dict(bests["film_solar"]["model"],strict=True)
                    for name,mode in (("film_solar","true"),("film_zero","constant"),("film_permuted","permuted")):
                        rows[name]=evaluate(model,loader(items,solar,mode),device)
                    report[cohort][y]={name:b.aggregate(v) for name,v in rows.items()}
                    if cohort=="paired_results":
                        report["contrasts"][y]={ref:exp.contrast(rows["film_solar"],rows[ref])
                            for ref in ("constant_control","frozen_C1","film_zero","film_permuted")}
                    for name,v in rows.items():
                        for r in v:stream.write(json.dumps(dict(year=y,method=name,**r),allow_nan=False)+"\n")
                    stream.flush();p.write_json(dest,report)
        report["status"]="smoke_complete" if args.smoke else "film_ablation_complete"
    except Exception as exc:
        import traceback
        report["status"]="blocked";report["errors"].append(type(exc).__name__+": "+str(exc));report["traceback"]=traceback.format_exc()
    finally:p.write_json(dest,report)
    print("Return only:",dest,report["status"],flush=True)
    if report["status"]=="blocked":raise SystemExit(2)

if __name__=="__main__":main()
