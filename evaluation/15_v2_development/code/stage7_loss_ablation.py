#!/usr/bin/env python3
# 损失函数四组消融
# 方法　从相同起点训练，在有效观测区比较物理通量 Huber 与相邻差分项。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage7_loss_ablation.py

"""Stage 7: four matched-budget warm-start loss ablations on all observed data.
No prior or solar input. Only the frozen development corpus.
Huber physical-flux and signed adjacent-difference losses are supervised
only on observed support. Fixed weights calibrated on training data only.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage7_loss_ablation.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import stage5b_prepare as p
import stage6a_direct as b
import stage6a_train_expanded as exp
import corpus_identity as identity

A2_SHA="e1b81ac20a1a87836f07139a86d41b2f01372790193ec61dc2c31d6ab2b73bb4"
A2_CKPT="021a504c30c14561ab7066104774ea6405f0d9085436bb2b1f60d3a76e241c52"
B_REPORT_SHA="4728d6a10e89a2f20f3b3217fbb9eb3961c1c705bb634d127deb99ad52484665"
ARMS={"C0":(False,False),"C1":(True,False),"C2":(False,True),"C3":(True,True)}
BS=16
SEED=b.SEED
CAL_N=256
GRAD_FRACTION=.5
RMSE_GUARD=.01
STRUCT_METRICS=("strong_rmse","peak_abs_error","edge_mae")
MASK_OFFSET=108

def huber(e):
    a=e.abs(); small=a.clamp(max=1.)
    return .5*small.square()+(a-small)

def masked_sum(v,m):
    return torch.where(m,v,torch.zeros_like(v)).sum((1,2,3))

def components(z,y,q,k):
    q=q.bool();k=k.bool();s=q|k
    log=(masked_sum((z-torch.log1p(y)).square(),q)/q.sum((1,2,3))).mean()
    f=torch.expm1(torch.where(q,z,torch.zeros_like(z)))
    f=torch.where(q,f,torch.where(k,y,torch.zeros_like(y)))
    physical=(masked_sum(huber(f-y),q)/q.sum((1,2,3))).mean()
    a=s[:,:,1:]&s[:,:,:-1]&(q[:,:,1:]|q[:,:,:-1])
    m=s&torch.roll(s,-1,3)&(q|torch.roll(q,-1,3))
    el=(f[:,:,1:]-f[:,:,:-1])-(y[:,:,1:]-y[:,:,:-1])
    em=(torch.roll(f,-1,3)-f)-(torch.roll(y,-1,3)-y)
    n=a.sum((1,2,3))+m.sum((1,2,3))
    edge=((masked_sum(huber(el),a)+masked_sum(huber(em),m))/n.clamp_min(1)).mean()
    return log,physical,edge

def test_loss():
    y=torch.zeros(1,1,80,96);q=torch.zeros_like(y,dtype=torch.bool);k=q.clone()
    q[...,20,0]=True;k[...,20,-1]=True;y[...,20,0]=2;y[...,20,-1]=1
    z=torch.zeros_like(y,requires_grad=True)
    l,ph,e=components(z,y,q,k)
    assert torch.allclose(ph,torch.tensor(1.5)) and torch.allclose(e,torch.tensor(1.5))
    assert torch.equal(l,b.loss_fn(z,y,q))
    grad=torch.autograd.grad(l+ph+e,z)[0]
    assert torch.isfinite(grad).all() and (grad[~q]==0).all() and grad[q].abs().min()>0
    y2=y.clone();y2[~(q|k)]=1000
    z2=z.detach().clone();z2[~q]=3
    assert all(torch.equal(a,c) for a,c in zip(components(z,y,q,k),components(z2,y2,q,k)))
    k.zero_();assert components(z,y,q,k)[2].item()==0
    q[...,20,1]=True;y[...,20,1]=2
    z3=torch.log1p(y).requires_grad_()
    assert all(v.item()==0 for v in components(z3,y,q,k))
    print("CPU Huber, periodic seam, support, known hard-copy, zero-edge and gradient tests PASS")

def self_test():
    exp.self_test();test_loss()
    assert math.ceil(29145/BS)*20==36440
    print("Stage 7 CPU self-test PASS")

def calibrate(model,train,device):
    # Estimate loss sensitivity at the same frozen A2 output, on deterministic
    # training-only masks. CPU output gradients, not parameter gradient norms.
    train.epoch=MASK_OFFSET-1
    indices=exp.sample_indices(len(train),min(CAL_N,len(train)),7,0)
    model.eval();records=[];cases=[]
    for x,y,q,names,_ in DataLoader(Subset(train,indices),batch_size=BS,shuffle=False,num_workers=0):
        with torch.no_grad():z=model(x.to(device)).cpu()
        z=z.detach().requires_grad_(True)
        vals=components(z,y,q,x[:,1:2].bool())
        norms=[float(torch.autograd.grad(v,z,retain_graph=(i<2))[0].square().sum().sqrt()) for i,v in enumerate(vals)]
        p.require(all(math.isfinite(n) for n in norms) and norms[0]>0,"Invalid calibration gradient")
        records.append({"grad_norms":norms,"losses":[float(v.detach()) for v in vals],"n":len(x)})
        cases.extend(names)
    # Each auxiliary is individually targeted to half of the base gradient
    # norm at initialization. Clamp only the loss weight (not any flux).
    ratios={}
    for j,key in ((1,"physical"),(2,"edge")):
        r=[a["grad_norms"][0]/a["grad_norms"][j] for a in records if a["grad_norms"][j]>1e-12]
        p.require(len(r)>=max(1,math.ceil(len(records)/2)),"Too few nonzero "+key+" calibration gradients")
        med=float(np.median(r));w=min(1.,GRAD_FRACTION*med)
        p.require(math.isfinite(w) and w>0,"Invalid auxiliary weight")
        ratios[key]={"weight":w,"median_log_to_aux_gradient_norm":med,
                     "nonzero_batches":len(r),"weight_cap_active":GRAD_FRACTION*med>1.}
    return {"samples":len(indices),"case_ids":cases,"batches":records,
            "target_fraction":GRAD_FRACTION,"max_weight":1.,"weights":ratios,
            "method":"median batch output-gradient norm ratio at frozen A2; training only; no validation tuning"}

def structure_score(val,reference,allow_missing=False):
    # Lower is better. Normalize each absolute error to the frozen A2 value
    # for the same year, then give both years and all three metrics equal weight.
    vals=[]
    for year in ("2007","2015"):
        a=val[year]["all"];r=reference[year]["all"]
        if a["rmse"]>r["rmse"]*(1+RMSE_GUARD):return None
        for k in STRUCT_METRICS:
            valid=r[k] is not None and r[k]>0 and a[k] is not None and math.isfinite(a[k])
            if not valid and allow_missing:return None
            p.require(valid,"Invalid structure metric")
            vals.append(a[k]/r[k])
    return float(np.mean(vals))

def seed_all(device):
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    if device.startswith("npu"):torch.npu.manual_seed_all(SEED)
    elif device.startswith("cuda"):torch.cuda.manual_seed_all(SEED)

def load_data(args,report,base,review):
    _,old=b.load_manifest(args.data_root,report)
    new=exp.load_expanded(args.expanded_root)
    tr=[(args.data_root,r) for r in old["train"]]+[(args.expanded_root,r) for r in new if r["role"]=="train"]
    vr={"2007":[(args.data_root,r) for r in old["validation"]],
        "2015":[(args.expanded_root,r) for r in new if r["role"]=="validation"]}
    refs=tr+vr["2007"]+vr["2015"]
    p.require(len(tr)==29145 and {y:len(v) for y,v in vr.items()}=={"2007":4895,"2015":4924}
              and len({r["case"] for _,r in refs})==len(refs)
              and len({r["source"] for _,r in refs})==len(refs),"Merged corpus count/identity")
    if args.smoke:
        tr=tr[:4]+tr[4429:4433];vr={y:v[:8] for y,v in vr.items()}
    def load(rows,training,label):
        items=[]
        for i,(root,r) in enumerate(rows,1):
            items.append(exp.compact(root,r,training))
            if i%2000==0 or i==len(rows):print("Verified",label,i,len(rows),flush=True)
        return items
    train=load(tr,True,"train");val={y:load(v,False,"validation "+y) for y,v in vr.items()}
    sel={y:v if args.smoke else b.val_subset(v) for y,v in val.items()}
    if args.smoke:paired=sel
    else:
        p.require({y:[a[0]["case"] for a in v] for y,v in sel.items()}==base["selection_case_ids"],"A2 fixed selection changed")
        paired={}
        for y,v in val.items():
            index={a[0]["case"]:a for a in v}
            paired[y]=[index[case] for case in review["selection_case_ids"][y]]
            p.require(len(paired[y])==288 and all(a[3].any(axis=(1,2)).all() for a in paired[y]),"Paired validation geometry")
    report["data_counts"]={"train":len(train),"validation":{y:len(v) for y,v in val.items()},
                          "train_by_year":dict(Counter(a[0]["month"][:4] for a in train))}
    report["selection_case_ids"]={y:[a[0]["case"] for a in v] for y,v in sel.items()}
    report["paired_reference_case_ids"]={y:[a[0]["case"] for a in v] for y,v in paired.items()}
    return train,val,sel,paired

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--device",default="npu:0")
    ap.add_argument("--epochs",type=int,default=20)
    ap.add_argument("--data-root",type=Path,default=p.OUT/"5b_full_qc")
    ap.add_argument("--expanded-root",type=Path,default=p.OUT/"6a_expanded_corpus")
    ap.add_argument("--a2-result",type=Path,default=p.OUT/"stage6a_expanded_train/stage6a_expanded_train_summary.json")
    ap.add_argument("--b-result",type=Path,default=p.OUT/"stage6b_train/stage6b_train_summary.json")
    ap.add_argument("--output-root",type=Path)
    args=ap.parse_args()
    if args.self_test:self_test();return
    p.require(args.epochs>=1,"Positive epoch budget")
    out=(args.output_root or p.OUT/("stage7_loss_smoke" if args.smoke else "stage7_loss_train")).resolve()
    roots=[p.ROOT,args.data_root.resolve(),args.expanded_root.resolve(),args.a2_result.parent.resolve(),args.b_result.parent.resolve()]
    p.require(all(out!=r and r not in out.parents and out not in r.parents for r in roots),"Use independent output directory")
    if args.resume:p.require(out.is_dir(),"No run directory")
    else:out.mkdir(parents=True,exist_ok=False)
    import fcntl
    lock=(out/"run.lock").open("a")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    dest=out/"stage7_loss_summary.json"
    config={"script_sha256":p.sha(Path(__file__)),"helpers":{m.__name__:p.sha(Path(m.__file__)) for m in (p,b,exp,identity)},
        "a2_report_sha256":A2_SHA,"a2_checkpoint_sha256":A2_CKPT,"b_report_sha256":B_REPORT_SHA,
        "data_root":str(args.data_root.resolve()),"expanded_root":str(args.expanded_root.resolve()),
        "a2_result":str(args.a2_result.resolve()),"b_result":str(args.b_result.resolve()),
        "device":args.device,"epochs":args.epochs,"smoke":args.smoke}
    report={"stage":"7","status":"running","config":config,"reserved_years_opened":False,
        "prior_or_solar_input":False,"seed":SEED,"batch_size":BS,"arms":{},"errors":[],
        "policy":{"warm_start":"same frozen A2 checkpoint for all arms; fresh AdamW",
            "arms":{a:{"physical":f,"edge":g} for a,(f,g) in ARMS.items()},
            "optimizer":"AdamW lr 5e-5 wd 1e-4 FP32 gradient clip 1",
            "schedule":"fixed full epochs, cosine eta_min 1e-6",
            "loss":"per-acquisition Q log MSE plus selected physical/edge Huber delta=1 in F/F0; F0=1 physical unit",
            "edge":"S=K|Q, both endpoints observed and at least one Q; known copied, MLT wraps; no valid edge gives zero",
            "mask_epoch_offset":MASK_OFFSET,"primary_selection":"min dual-year equal-weight physical RMSE",
            "secondary_selection":{"rmse_guard_each_year_relative_to_frozen_A2":RMSE_GUARD,
               "score":"mean ratio to frozen A2 of strong RMSE, peak absolute error and edge MAE, equally weighted across metrics and years",
               "note":"Development screening rule, not a statistical noninferiority bound; only epochs 1+ eligible"}}}
    previous=None
    if args.resume:
        previous=json.loads(dest.read_text())
        p.require(previous["config"]==config,"Resume configuration differs; existing report preserved")
        report=previous.copy();report["status"]="running";report["errors"]=[]
        report.pop("traceback",None)
    try:
        p.require(p.sha(args.a2_result)==A2_SHA and p.sha(args.a2_result.parent/"best.pth")==A2_CKPT and p.sha(args.b_result)==B_REPORT_SHA,"Reviewed evidence fingerprint changed")
        base=json.loads(args.a2_result.read_text());review=json.loads(args.b_result.read_text())
        p.require(base["status"]=="expanded_training_complete" and review["status"]=="paired_training_complete" and
            not base["errors"] and not review["errors"] and base["reserved_years_opened"] is False and review["reserved_years_opened"] is False,"Previous-stage gate")
        for m,key in ((p,"prepare_sha256"),(b,"base_module_sha256"),(exp,"script_sha256"),(identity,"identity_sha256")):
            p.require(config["helpers"][m.__name__]==base["config"][key],"Frozen helper changed: "+m.__name__)
        p.write_json(dest,report)
        tr,va,sel,paired=load_data(args,report,base,review)
        torch.set_num_threads(4)
        if args.device.startswith("npu"):
            import torch_npu
            torch.npu.set_device(args.device)
        elif args.device.startswith("cuda"):torch.cuda.set_device(args.device)
        device=torch.device(args.device);seed_all(args.device)
        frozen=torch.load(args.a2_result.parent/"best.pth",map_location="cpu",weights_only=True)
        model=b.UNet().to(device);model.load_state_dict(frozen["model"],strict=True)
        p.require(sum(v.numel() for v in model.parameters())==base["parameters"],"Model size differs")
        loaders={y:exp.loader(v) for y,v in sel.items()}
        paired_loaders={y:exp.loader(v) for y,v in paired.items()}
        reference=exp.scores(model,loaders,device)
        paired_reference=exp.scores(model,paired_loaders,device)
        report["frozen_A2_selection"]=reference;report["frozen_A2_paired_reference"]=paired_reference
        if not args.smoke:
            for y in sel:
                p.require(abs(reference[y]["all"]["rmse"]-base["paired_selection_results"][y]["expanded_selected"]["all"]["rmse"])<=5e-5,"A2 development reproduction differs")
                p.require(abs(paired_reference[y]["all"]["rmse"]-review["paired_results"][y]["expanded_direct_unet"]["all"]["rmse"])<=5e-5,"A2 paired reproduction differs")
        train=b.Samples(tr,True)
        if previous is not None and "calibration" in previous:cal=previous["calibration"]
        else:
            p.require(not any(out.glob("C*/training_state.pth")),"Existing checkpoints without fixed calibration")
            cal=calibrate(model,train,device)
        report["calibration"]=cal
        wf=cal["weights"]["physical"]["weight"];wg=cal["weights"]["edge"]["weight"]
        p.require(all(math.isfinite(w) and 0<w<=1 for w in (wf,wg)),"Fixed weight invalid")
        print("Fixed weights",wf,wg,flush=True)
        p.write_json(dest,report)
        epochs=1 if args.smoke else args.epochs
        candidates={}
        for arm,(use_f,use_g) in ARMS.items():
            folder=out/arm;folder.mkdir(exist_ok=args.resume)
            statefile=folder/"training_state.pth"
            seed_all(args.device);model=b.UNet().to(device);model.load_state_dict(frozen["model"],strict=True)
            opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=1e-4)
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-6)
            history=[];best=None;struct=None;done=updates=presentations=0
            if args.resume and statefile.is_file():
                state=torch.load(statefile,map_location="cpu",weights_only=True)
                p.require(state["config"]==config and state["arm"]==arm and state["weights"]==[wf,wg],"State configuration differs")
                model.load_state_dict(state["model"],strict=True);opt.load_state_dict(state["optimizer"]);sch.load_state_dict(state["scheduler"])
                history=state["history"];best=state["best"];struct=state["struct"];done=state["done"];updates=state["updates"];presentations=state["presentations"]
            for i in range(done,epochs):
                train.epoch=MASK_OFFSET+i;model.train();sums=np.zeros(4);count=0
                order=exp.sample_indices(len(tr),len(tr),7,i+1)
                lr=float(opt.param_groups[0]["lr"])
                for x,y,q,_,_ in DataLoader(Subset(train,order),batch_size=BS,shuffle=False,num_workers=0):
                    x=x.to(device);y=y.to(device);q=q.to(device)
                    opt.zero_grad(set_to_none=True)
                    z=model(x);l,ph,e=components(z,y,q,x[:,1:2].bool())
                    loss=l
                    if use_f:loss=loss+wf*ph
                    if use_g:loss=loss+wg*e
                    values=torch.stack((loss,l,ph,e)).detach()
                    p.require(bool(torch.isfinite(values).all().item()),"Nonfinite loss components")
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    p.require(bool(torch.isfinite(norm).item()),"Nonfinite gradient")
                    opt.step();updates+=1;presentations+=len(x);count+=len(x)
                    sums+=np.asarray(values.cpu().tolist())*len(x)
                val=exp.scores(model,loaders,device);score=exp.composite(val)
                p.require(math.isfinite(score),"Nonfinite validation")
                ss=structure_score(val,reference,allow_missing=args.smoke)
                sch.step();done=i+1
                if best is None or score<best["selection_rmse"]:best=exp.snapshot(model,arm,done,updates,score)
                if ss is not None and (struct is None or ss<struct["structure_score"]):
                    struct=exp.snapshot(model,arm,done,updates,score);struct["structure_score"]=ss
                history.append(dict(epoch=done,updates=updates,presentations=presentations,
                    train_total=float(sums[0]/count),train_log_mse=float(sums[1]/count),
                    train_physical_huber=float(sums[2]/count),train_edge_huber=float(sums[3]/count),
                    validation=val,balanced_rmse=score,structure_score=ss,lr=lr,next_lr=float(opt.param_groups[0]["lr"])))
                exp.atomic_save(dict(config=config,arm=arm,weights=[wf,wg],done=done,updates=updates,presentations=presentations,
                    history=history,best=best,struct=struct,model=exp.cpu_tree(model.state_dict()),optimizer=exp.cpu_tree(opt.state_dict()),
                    scheduler=sch.state_dict()),statefile)
                report["arms"][arm]={"history":history,"completed_epochs":done,"updates":updates,"presentations":presentations,
                    "best_epoch":best["index"],"best_rmse":best["selection_rmse"],
                    "structure_best_epoch":None if struct is None else struct["index"]}
                p.write_json(dest,report)
                print(arm,f"epoch {done}/{epochs} updates={updates} RMSE={score:.6f} total={sums[0]/count:.6f} struct={ss}",flush=True)
            p.require(done==epochs and updates==epochs*math.ceil(len(tr)/BS) and presentations==epochs*len(tr),"Budget mismatch")
            exp.atomic_save(best,folder/"best.pth");candidates[arm]=best
            rec={"history":history,"completed_epochs":done,"updates":updates,"presentations":presentations,
                "best_epoch":best["index"],"best_rmse":best["selection_rmse"],"checkpoint_sha256":p.sha(folder/"best.pth"),
                "structure_best_epoch":None if struct is None else struct["index"]}
            if struct is not None:
                exp.atomic_save(struct,folder/"best_structure.pth")
                rec.update(structure_score=struct["structure_score"],structure_rmse=struct["selection_rmse"],
                           structure_checkpoint_sha256=p.sha(folder/"best_structure.pth"))
                if struct["index"]!=best["index"]:candidates[arm+"_structure"]=struct
            report["arms"][arm]=rec;p.write_json(dest,report)
        candidates={"frozen_A2":frozen,**candidates}
        report["selection_results"]={};report["paired_results"]={};report["full_validation"]={};report["contrasts"]={}
        # Each cohort has the exact same methods/targets; no cross-cohort comparisons.
        model=b.UNet().to(device)
        with (out/"selection_per_sector.jsonl").open("w") as mf,(out/"full_validation_per_sector.jsonl").open("w") as vf:
            for y in sel:
                for cohort,items in (("selection",sel[y]),("paired",paired[y])):
                    comparisons={}
                    if cohort=="selection":comparisons=b.baselines(items)
                    for name,ck in candidates.items():
                        model.load_state_dict(ck["model"],strict=True)
                        comparisons[name]=b.evaluate(model,exp.loader(items),device)
                    dest_key="selection_results" if cohort=="selection" else "paired_results"
                    report[dest_key][y]={name:b.aggregate(rows) for name,rows in comparisons.items()}
                    report["contrasts"][cohort+"_"+y]={
                        name:{ref:exp.contrast(comparisons[name],comparisons[ref]) for ref in ("C0","frozen_A2") if name!=ref}
                        for name in candidates if name!="frozen_A2"}
                    for name,rows in comparisons.items():
                        for r in rows:mf.write(json.dumps(dict(cohort=cohort,year=y,method=name,**r),allow_nan=False)+"\n")
                report["full_validation"][y]={}
                full_loader=exp.loader(va[y])
                for name,ck in candidates.items():
                    model.load_state_dict(ck["model"],strict=True)
                    rows=b.evaluate(model,full_loader,device)
                    report["full_validation"][y][name]=b.aggregate(rows)
                    for r in rows:vf.write(json.dumps(dict(year=y,method=name,**r),allow_nan=False)+"\n")
                mf.flush();vf.flush();p.write_json(dest,report)
        report["status"]="smoke_complete" if args.smoke else "loss_ablation_complete"
    except Exception as exc:
        import traceback
        report["status"]="blocked";report["errors"].append(type(exc).__name__+": "+str(exc));report["traceback"]=traceback.format_exc()
    finally:p.write_json(dest,report)
    print("Return only:",dest,report["status"],flush=True)
    if report["status"]=="blocked":raise SystemExit(2)

if __name__=="__main__":main()
