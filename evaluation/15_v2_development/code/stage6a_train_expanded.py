#!/usr/bin/env python3
# 训练数据规模的影响
# 方法　固定架构和更新预算比较扩展样本，再评估延长训练的效果。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage6a_train_expanded.py

"""6a.3: matched-update data-scale experiment, followed by extended training.
Reuse 6a architecture/loss/geometry unchanged. Only development data.
Matched phase: 88 rounds x 4429 presentations, same 277 updates/round
and 2007 validation LR schedule as 6a. Extended phase: full corpus passes,
fresh lower-LR optimizer at matched endpoint, equal-year validation selection.
One JSON report; atomic boundary checkpoint permits explicit --resume.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage6a_train_expanded.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import stage5b_prepare as p
import stage6a_direct as b
import corpus_identity as identity

EXP_SHA="808f19f2458ab77e110cd17f3333e96d7bc594344981c4e34f7534a5ad8dc88e"
EXP_MANIFEST="670c37fd4426d8bdfb93ee6e6df60193e9e2f6b07b780b77e273911f6a843fa0"
BASE_SHA="9c2e2f196d5899764c6544b8e8e116c61139f03ffc2f9996cd48c0ced3c477b7"
BASE_CKPT="d6ff78ff5c632e172e40e249436d727cde95e16aed518f48792f4117041d599e"
BASE_SCRIPT="6a5cd644dc5d48cf7e1cf33b730bf43bf5ff01aa2658d9add7b2ea32075ddab0"
YEARS={"2010":4926,"2011":4956,"2012":4860,"2013":4933,"2014":5041,"2015":4924}
N=29145
OLD_N=4429
ROUNDS=88
MATCH_UPDATES=24376
MATCH_PRESENTATIONS=389752
BS=16
SEED=b.SEED

def load_expanded(root):
    root=root.resolve()
    sf=root/"stage6a_expand_summary.json";mf=root/"manifest.jsonl"
    p.require(p.sha(sf)==EXP_SHA and p.sha(mf)==EXP_MANIFEST,"Expansion fingerprint differs")
    d=json.loads(sf.read_text())
    p.require(d["status"]=="expanded_prepared" and not d["errors"] and d["reserved_years_opened"] is False,"Expansion gate")
    rows=[json.loads(s) for s in mf.read_text().splitlines() if s.strip()]
    p.require(len(rows)==30008,"Expanded manifest row count")
    prepared=[]
    for r in rows:
        role=r["role"];month=r["month"];year=month[:4]
        a=datetime.fromisoformat(r["start"]);z=datetime.fromisoformat(r["end"])
        p.require(year in YEARS and role==("validation" if year=="2015" else "train"),"Forbidden expansion split")
        p.require(a.strftime("%Y-%m")==z.strftime("%Y-%m")==month and a<z,"Unexpected interval")
        if r.get("npz"):
            rel=Path(r["npz"])
            p.require(r["qc_status"]=="pass" and not rel.is_absolute() and len(rel.parts)==3 and rel.parts[:2]==(role,month)
                      and rel.name==r["case"]+".npz" and (root/rel).resolve().is_relative_to(root),"Bad prepared record")
            prepared.append(r)
    p.require(Counter(r["month"][:4] for r in prepared)==Counter(YEARS),"Prepared per-year counts differ")
    p.require(sum(r["qc_status"]=="identity_collision" for r in rows)==128,"Expansion collision count")
    p.require(len({r["case"] for r in prepared})==len({r["npz"] for r in prepared})==len(prepared),"Prepared identity collision")
    counts=Counter(r["role"] for r in prepared if r["solar_status"]=="raw_complete")
    p.require(counts==Counter(train=12699,validation=2398),"Expanded paired counts")
    return sorted(prepared,key=lambda r:(r["start"],r["case"]))

def compact(root,r,training):
    r,g,s,q,opt=b.check_sample(root,r)
    # Fixed masks checked but not retained for training; dynamically generated.
    return ({k:r[k] for k in ("case","month","start")},g,s,None if training else q,opt)

def sample_indices(n,k,phase,index):
    # Independent reproducible permutation per round; no repeats within round.
    return np.random.default_rng(np.random.SeedSequence([SEED,phase,index])).permutation(n)[:k].tolist()

def snapshot(model,phase,index,updates,score):
    return {"model":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
            "phase":phase,"index":index,"updates":updates,"selection_rmse":score}

def cpu_tree(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu()
    if isinstance(x,dict):return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu_tree(v) for v in x]
    if isinstance(x,tuple):return tuple(cpu_tree(v) for v in x)
    return x

def atomic_save(obj,path):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp);os.replace(tmp,path)

def contrast(a,b_rows):
    ref={(r["case"],r["width"]):r["rmse"] for r in b_rows}
    p.require(len(ref)==len(b_rows)==len(a) and set(ref)=={(r["case"],r["width"]) for r in a},"Paired targets differ")
    groups=defaultdict(list)
    for r in a:groups[r["case"]].append(r["rmse"]-ref[(r["case"],r["width"])])
    delta=np.array([np.mean(v) for v in groups.values()])
    rng=np.random.default_rng(SEED)
    ci=np.quantile(delta[rng.integers(0,len(delta),size=(5000,len(delta)))].mean(axis=1),[.025,.975])
    return {"mean_rmse_difference":float(delta.mean()),"acquisition_wins":int((delta<0).sum()),
        "acquisitions":len(delta),"descriptive_acquisition_bootstrap_95pct":ci.tolist(),
        "note":"Development validation; not independent or storm-cluster inference."}

def loader(items):
    return DataLoader(b.Samples(items),batch_size=BS,shuffle=False,num_workers=0)

def scores(model,loaders,device):
    return {y:b.aggregate(b.evaluate(model,ld,device)) for y,ld in loaders.items()}

def composite(metrics):
    return (metrics["2007"]["all"]["rmse"]+metrics["2015"]["all"]["rmse"])/2

def optimizer(model,phase):
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4 if phase=="matched" else 7.5e-5,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.5,
        patience=8 if phase=="matched" else 4,threshold=.001,threshold_mode="rel",min_lr=1e-6)
    return opt,scheduler

def self_test():
    b.self_test()
    assert math.ceil(OLD_N/BS)*ROUNDS==MATCH_UPDATES and OLD_N*ROUNDS==MATCH_PRESENTATIONS
    a=sample_indices(N,OLD_N,1,0)
    assert len(a)==len(set(a))==OLD_N and a==sample_indices(N,OLD_N,1,0)
    assert a!=sample_indices(N,OLD_N,1,1)
    assert len(set(sample_indices(20,20,2,1)))==20
    # CPU serialization of complete optimizer/scheduler state and resumed update.
    import tempfile
    model=torch.nn.Linear(2,1);opt,sch=optimizer(model,"matched")
    x=torch.ones(1,2)
    opt.zero_grad();model(x).square().sum().backward();opt.step();sch.step(.5)
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"state.pth"
        atomic_save({"model":cpu_tree(model.state_dict()),"optimizer":cpu_tree(opt.state_dict()),"scheduler":sch.state_dict()},path)
        saved=torch.load(path,map_location="cpu",weights_only=True)
        other=torch.nn.Linear(2,1);other.load_state_dict(saved["model"])
        opt2,sch2=optimizer(other,"matched");opt2.load_state_dict(saved["optimizer"]);sch2.load_state_dict(saved["scheduler"])
        for m,o in ((model,opt),(other,opt2)):
            o.zero_grad();m(x).square().sum().backward();o.step()
        assert all(torch.equal(a,c) for a,c in zip(model.parameters(),other.parameters()))
    print("6a.3 matched budget, deterministic sampling and boundary state resume PASS")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--device",default="npu:0")
    ap.add_argument("--max-full-epochs",type=int,default=40)
    ap.add_argument("--data-root",type=Path,default=p.OUT/"5b_full_qc")
    ap.add_argument("--expanded-root",type=Path,default=p.OUT/"6a_expanded_corpus")
    ap.add_argument("--baseline",type=Path,default=p.OUT/"stage6a_direct_v3/stage6a_summary.json")
    ap.add_argument("--output-root",type=Path)
    args=ap.parse_args()
    if args.self_test:self_test();return
    p.require(args.max_full_epochs>=20 or args.smoke,"Full phase budget must be at least 20 epochs")
    out=(args.output_root or p.OUT/("stage6a_expanded_smoke" if args.smoke else "stage6a_expanded_train")).resolve()
    roots=[p.ROOT,args.data_root.resolve(),args.expanded_root.resolve(),args.baseline.parent.resolve()]
    p.require(all(out!=r and r not in out.parents and out not in r.parents for r in roots),"Use independent output directory")
    statefile=out/"training_state.pth";dest=out/"stage6a_expanded_train_summary.json"
    if args.resume:p.require(statefile.is_file(),"No boundary checkpoint for resume")
    else:out.mkdir(parents=True,exist_ok=False)
    # Server is Linux; prevent concurrent writers even during an explicit resume.
    import fcntl
    lock_handle=(out/"run.lock").open("a")
    try:fcntl.flock(lock_handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError("Another process is already using this run directory")
    config={"script_sha256":p.sha(Path(__file__)),"base_module_sha256":p.sha(Path(b.__file__)),
        "identity_sha256":p.sha(Path(identity.__file__)),"prepare_sha256":p.sha(Path(p.__file__)),
        "expansion_sha256":EXP_SHA,"expansion_manifest_sha256":EXP_MANIFEST,"baseline_sha256":BASE_SHA,
        "device":args.device,"max_full_epochs":args.max_full_epochs,"smoke":args.smoke,
        "data_root":str(args.data_root.resolve()),"expanded_root":str(args.expanded_root.resolve()),
        "baseline":str(args.baseline.resolve())}
    report={"stage":"6a.3","status":"running","config":config,"reserved_years_opened":False,
        "prior_or_solar_input":False,"seed":SEED,"batch_size":BS,"history":[],"errors":[],
        "policy":{"matched_rounds":ROUNDS,"matched_samples_per_round":OLD_N,"matched_updates":MATCH_UPDATES,
                  "matched_selection":"2007 only, same LR schedule as 6a.1",
                  "extended":"full corpus each epoch; reset AdamW at matched endpoint, lr 7.5e-5",
                  "extended_selection":"equal mean of 2007 and 2015 acquisition-mean RMSE",
                  "extended_min_epochs":20,"extended_patience":10,"relative_threshold":.001}}
    try:
        p.require(config["base_module_sha256"]==BASE_SCRIPT,"Original model/training module changed")
        p.require(p.sha(args.baseline)==BASE_SHA and p.sha(args.baseline.parent/"best.pth")==BASE_CKPT,"Baseline fingerprint differs")
        base=json.loads(args.baseline.read_text())
        p.require(base["status"]=="direct_complete" and base["optimizer_updates"]==MATCH_UPDATES and
                  base["sample_presentations"]==MATCH_PRESENTATIONS and base["reserved_years_opened"] is False,"Baseline gate")
        _,old=b.load_manifest(args.data_root,report)
        new=load_expanded(args.expanded_root)
        train_refs=[(args.data_root,r) for r in old["train"]]+[(args.expanded_root,r) for r in new if r["role"]=="train"]
        val_refs={"2007":[(args.data_root,r) for r in old["validation"]],
                  "2015":[(args.expanded_root,r) for r in new if r["role"]=="validation"]}
        refs=train_refs+val_refs["2007"]+val_refs["2015"]
        p.require(len(train_refs)==N and len(val_refs["2007"])==4895 and len(val_refs["2015"])==4924 and
                  len({r["case"] for _,r in refs})==len(refs),"Merged split identity/count mismatch")
        p.require(len({r["source"] for _,r in refs})==len(refs),"Merged source path duplicate")
        if args.smoke:
            # Mix the old and new train cohorts and include both validation years.
            train_refs=train_refs[:4]+train_refs[OLD_N:OLD_N+4]
            val_refs={y:v[:8] for y,v in val_refs.items()}
        if not args.resume:p.write_json(dest,report)
        def load_items(refs,training,label):
            print(f"Authenticating {label}: {len(refs)} NPZ files",flush=True)
            items=[]
            for i,(root,r) in enumerate(refs,1):
                items.append(compact(root,r,training))
                if i%2000==0 or i==len(refs):print(f"Verified {label}: {i}/{len(refs)}",flush=True)
            return items
        tr=load_items(train_refs,True,"train")
        va={y:load_items(v,False,"validation "+y) for y,v in val_refs.items()}
        sel={y:(items if args.smoke else b.val_subset(items)) for y,items in va.items()}
        if not args.smoke:p.require([a[0]["case"] for a in sel["2007"]]==base["selection_case_ids"],"2007 fixed cohort changed")
        report["data_counts"]={"train":len(tr),"validation":{y:len(v) for y,v in va.items()},
             "train_by_year":dict(Counter(a[0]["month"][:4] for a in tr))}
        report["selection_case_ids"]={y:[a[0]["case"] for a in v] for y,v in sel.items()}
        # Baseline and new model use identical fixed validation targets.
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
        seed()
        loaders={y:loader(v) for y,v in sel.items()}
        model=b.UNet().to(device)
        report["parameters"]=sum(v.numel() for v in model.parameters())
        p.require(report["parameters"]==base["parameters"],"Architecture size mismatch")
        if args.resume:
            state=torch.load(statefile,map_location="cpu",weights_only=True)
            p.require(state["config"]==config,"Resume config differs")
            report=state["report"];report["status"]="running";report["errors"]=[]
            report.pop("traceback",None)
            model.load_state_dict(state["model"],strict=True)
            phase=state["phase"];matched_done=state["matched_done"];full_done=state["full_done"]
            updates=state["updates"];presentations=state["presentations"]
            stale=state["stale"];progress_best=state["progress_best"]
            best_match=state["best_match"];end_match=state["end_match"];best_full=state["best_full"]
            opt,sch=optimizer(model,phase)
            opt.load_state_dict(state["optimizer"]);sch.load_state_dict(state["scheduler"])
            print("Resume",phase,matched_done,full_done,updates,flush=True)
        else:
            model.load_state_dict(torch.load(args.baseline.parent/"best.pth",map_location="cpu",weights_only=True)["model"],strict=True)
            report["original_checkpoint_selection"]=scores(model,loaders,device)
            if not args.smoke:
                reproduced=report["original_checkpoint_selection"]["2007"]["all"]["rmse"]
                reference=base["paired_selection_results"]["direct_unet"]["all"]["rmse"]
                p.require(abs(reproduced-reference)<=5e-5,"Original checkpoint evaluation changed")
                report["baseline_reproduction_abs_delta"]=abs(reproduced-reference)
            seed();model=b.UNet().to(device)
            phase="matched";matched_done=full_done=updates=presentations=stale=0;progress_best=float("inf")
            best_match=end_match=best_full=None
            opt,sch=optimizer(model,phase)
        train=b.Samples(tr,True)
        def save():
            state={"config":config,"report":report,"phase":phase,"matched_done":matched_done,"full_done":full_done,
                "updates":updates,"presentations":presentations,"stale":stale,"progress_best":progress_best,
                "best_match":best_match,"end_match":end_match,"best_full":best_full,
                "model":cpu_tree(model.state_dict()),"optimizer":cpu_tree(opt.state_dict()),"scheduler":sch.state_dict()}
            atomic_save(state,statefile);p.write_json(dest,report)
        def train_round(indices,mask_epoch):
            nonlocal updates,presentations
            train.epoch=mask_epoch;model.train();total=0.;count=0
            for x,y,q,_,_ in DataLoader(Subset(train,indices),batch_size=BS,shuffle=False,num_workers=0):
                x=x.to(device);y=y.to(device);q=q.to(device)
                opt.zero_grad(set_to_none=True)
                loss=b.loss_fn(model(x),y,q)
                p.require(bool(torch.isfinite(loss).item()),"Nonfinite loss")
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                p.require(bool(torch.isfinite(norm).item()),"Nonfinite gradient")
                opt.step();updates+=1;presentations+=len(x);count+=len(x);total+=float(loss.item())*len(x)
            return total/count
        # Matched rounds have identical batch cardinalities and validation cadence.
        target_rounds=1 if args.smoke else ROUNDS
        if phase=="matched":
            for i in range(matched_done,target_rounds):
                indices=sample_indices(len(tr),min(OLD_N,len(tr)),1,i)
                lr=float(opt.param_groups[0]["lr"])
                loss=train_round(indices,i)
                val=scores(model,{"2007":loaders["2007"]},device);score=val["2007"]["all"]["rmse"]
                sch.step(score);matched_done=i+1
                if best_match is None or score<best_match["selection_rmse"]:
                    best_match=snapshot(model,phase,matched_done,updates,score)
                report["history"].append(dict(phase=phase,index=matched_done,updates=updates,presentations=presentations,
                    train_log_mse=loss,validation=val,lr=lr,next_lr=float(opt.param_groups[0]["lr"])))
                save()
                print(f"matched round {matched_done}/{target_rounds} updates={updates} RMSE07={score:.6f} loss={loss:.6f} lr={lr:.2e}",flush=True)
            if not args.smoke:p.require(updates==MATCH_UPDATES and presentations==MATCH_PRESENTATIONS,"Matched budget mismatch")
            end_val=scores(model,loaders,device)
            end_match=snapshot(model,"matched_endpoint",matched_done,updates,end_val["2007"]["all"]["rmse"])
            model.load_state_dict(best_match["model"],strict=True)
            report["matched_best_2007_selection"]=scores(model,loaders,device)
            report["matched_endpoint_selection"]=end_val
            report["matched_best_round"]=best_match["index"];report["matched_best_updates"]=best_match["updates"]
            # Re-evaluate exact matched endpoint, then begin a documented restart.
            model.load_state_dict(end_match["model"],strict=True)
            phase="extended";opt,sch=optimizer(model,phase)
            best_full=snapshot(model,"extended_start",0,updates,composite(end_val))
            progress_best=best_full["selection_rmse"];stale=0
            report["extended_stop_reason"]="max_full_epochs";save()
        if phase=="extended":
            target_full=1 if args.smoke else args.max_full_epochs
            for i in range(full_done,target_full):
                if not args.smoke and full_done>=20 and stale>=10:
                    report["extended_stop_reason"]="validation_plateau";break
                lr=float(opt.param_groups[0]["lr"])
                loss=train_round(sample_indices(len(tr),len(tr),2,i),target_rounds+i)
                val=scores(model,loaders,device);score=composite(val)
                sch.step(score);full_done=i+1
                if score<progress_best*(1-.001):progress_best=score;stale=0
                else:stale+=1
                if score<best_full["selection_rmse"]:best_full=snapshot(model,phase,full_done,updates,score)
                report["history"].append(dict(phase=phase,index=full_done,updates=updates,presentations=presentations,
                    train_log_mse=loss,validation=val,balanced_rmse=score,lr=lr,next_lr=float(opt.param_groups[0]["lr"]),stale=stale))
                if not args.smoke and full_done>=20 and stale>=10:report["extended_stop_reason"]="validation_plateau"
                save()
                print(f"full epoch {full_done}/{target_full} updates={updates} RMSE07={val['2007']['all']['rmse']:.6f} RMSE15={val['2015']['all']['rmse']:.6f} loss={loss:.6f} lr={lr:.2e}",flush=True)
                if report["extended_stop_reason"]=="validation_plateau":break
        k=min(OLD_N,len(tr))
        p.require(updates==matched_done*math.ceil(k/BS)+full_done*math.ceil(len(tr)/BS)
                  and presentations==matched_done*k+full_done*len(tr),"Final update/presentation accounting mismatch")
        seen=set()
        for i in range(matched_done):seen.update(sample_indices(len(tr),k,1,i))
        report["matched_unique_acquisitions"]=len(seen)
        report["matched_unique_by_year"]=dict(Counter(tr[i][0]["month"][:4] for i in seen))
        report["completed_matched_rounds"]=matched_done;report["completed_full_epochs"]=full_done
        report["optimizer_updates"]=updates;report["sample_presentations"]=presentations
        report["equivalent_full_passes"]=presentations/len(tr)
        report["selected_checkpoint"]={k:v for k,v in best_full.items() if k!="model"}
        report["checkpoints"]={}
        for name,ckpt in (("matched_best",best_match),("matched_endpoint",end_match),("best",best_full)):
            file=out/(name+".pth");atomic_save(ckpt,file);report["checkpoints"][name]=p.sha(file)
        # Compare all methods on exactly the same target set, never different years.
        report["paired_selection_results"]={};report["paired_contrasts"]={};report["full_validation"]={}
        with (out/"selection_per_sector.jsonl").open("w") as mf, (out/"full_validation_per_sector.jsonl").open("w") as vf:
            original=torch.load(args.baseline.parent/"best.pth",map_location="cpu",weights_only=True)
            models={"original_6a":original,"matched_best":best_match,"matched_endpoint":end_match,"expanded_selected":best_full}
            for y in ("2007","2015"):
                comparisons=b.baselines(sel[y])
                for name,ck in models.items():
                    model.load_state_dict(ck["model"],strict=True)
                    comparisons[name]=b.evaluate(model,loaders[y],device)
                report["paired_selection_results"][y]={name:b.aggregate(rows) for name,rows in comparisons.items()}
                report["paired_contrasts"][y]={name:{ref:contrast(comparisons[name],comparisons[ref]) for ref in ("original_6a","periodic_interpolation")}
                    for name in ("matched_best","matched_endpoint","expanded_selected")}
                for name,rows in comparisons.items():
                    for r in rows:mf.write(json.dumps(dict(year=y,method=name,**r),allow_nan=False)+"\n")
                report["full_validation"][y]={}
                for name in ("original_6a","expanded_selected"):
                    model.load_state_dict(models[name]["model"],strict=True)
                    records=b.evaluate(model,loader(va[y]),device)
                    report["full_validation"][y][name]=b.aggregate(records)
                    for r in records:vf.write(json.dumps(dict(year=y,method=name,**r),allow_nan=False)+"\n")
                p.write_json(dest,report)
        report["status"]="smoke_complete" if args.smoke else "expanded_training_complete"
    except Exception as e:
        import traceback
        report["status"]="blocked";report["errors"].append(type(e).__name__+": "+str(e));report["traceback"]=traceback.format_exc()
    finally:p.write_json(dest,report)
    print("Return only:",dest,report["status"],flush=True)
    if report["status"]=="blocked":raise SystemExit(2)

if __name__=="__main__":main()
