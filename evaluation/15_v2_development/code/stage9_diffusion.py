#!/usr/bin/env python3
# 条件残差扩散与概率评估
# 方法　仅对查询区加噪并多次采样，汇总逐扇区误差和概率指标。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/stage9_diffusion.py

"""9.1/9.2: query-masked conditional residual diffusion on real observations.
Only query pixels are diffused; no labels or pseudo residuals on native unknowns.
Inference takes K and a user-specified disjoint query mask, never full support S.
Development validation only. All generated arrays outside K|Q are undefined.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage9_diffusion.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse, hashlib, json, math, random, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
import stage5b_prepare as p
import stage6a_direct as b
import stage6a_train_expanded as exp
import corpus_identity as identity

S7_SHA="5074c7f1673ef3d8eb0555ff77a5c479c4f62cc5902f4a69ba48bb2a84a68116"
S8_SHA="5984169514f07ade9169c443c2567452ab922e6ccfeffcafc631cdcf87fe7b96"
BASE_CKPT="2a01ba3a8213059ed0bee3608158c05ce846efaa7843fed071350bc317ddf561"
SEED=b.SEED
T=200
BS=16
OFFSET=149
CAL_N=256
PILOT_STEPS=20
SELECT_DRAWS=8
FINAL_DRAWS=16

def schedule():
    # Cosine cumulative alpha with exact pure-noise endpoint; v prediction
    # remains well defined at alpha_bar[T]=0.
    a=np.cos((np.arange(T+1)/T+.008)/1.008*np.pi/2)**2
    a=a/a[0];a[0]=1.;a[-1]=0.
    return torch.tensor(a,dtype=torch.float32)

def coefficients(a,t):
    v=a[t].reshape(-1,1,1,1)
    return v.sqrt(),(1-v).sqrt()

def noisy_target(y,mu,q,noise,a,t,scale):
    # Never take a log of a native-unknown sentinel.
    safe=torch.where(q,y,torch.zeros_like(y))
    r=torch.where(q,(torch.log1p(safe)-mu)/scale,torch.zeros_like(mu))
    eps=torch.where(q,noise,torch.zeros_like(noise))
    A,B=coefficients(a,t)
    return A*r+B*eps,A*eps-B*r

def masked_mse(pred,target,q):
    e=torch.where(q,pred-target,torch.zeros_like(pred))
    return (e.square().sum((1,2,3))/q.sum((1,2,3))).mean()

class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.ModuleList([b.block(8,32),b.block(32,64),b.block(64,128)])
        self.mid=b.block(128,256)
        self.dec=nn.ModuleList([b.block(384,128),b.block(192,64),b.block(96,32)])
        self.time=nn.Sequential(nn.Linear(64,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
        self.mod=nn.ModuleList([nn.Linear(128,2*w) for w in (32,64,128,256,128,64,32)])
        for layer in self.mod:
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        self.head=nn.Conv2d(32,1,1)
        self.register_buffer("freq",torch.exp(-math.log(10000)*torch.arange(32,dtype=torch.float32)/31))
    def forward(self,x,mu,q,r,t):
        # K flux/mask/coordinates, C1 log estimate, query mask, noisy residual.
        x=torch.cat((x,mu,q.to(mu.dtype),torch.where(q,r,torch.zeros_like(r))),1)
        angles=t.float()[:,None]*self.freq[None,:]
        e=self.time(torch.cat((angles.sin(),angles.cos()),1))
        def mod(z,i):
            gain,shift=self.mod[i](e).chunk(2,1)
            return z*(1+gain[:,:,None,None])+shift[:,:,None,None]
        skips=[]
        for i,layer in enumerate(self.enc):
            x=mod(layer(x),i);skips.append(x);x=F.avg_pool2d(x,2)
        x=mod(self.mid(x),3)
        for i,(layer,s) in enumerate(zip(self.dec,reversed(skips))):
            x=mod(layer(torch.cat((F.interpolate(x,size=s.shape[-2:],mode="nearest"),s),1)),i+4)
        return torch.where(q,self.head(x),torch.zeros_like(mu))

def step_grid(steps):
    p.require(1<=steps<=T,"Invalid sampling steps")
    grid=np.rint(np.linspace(T,0,steps+1)).astype(int).tolist()
    p.require(grid[0]==T and grid[-1]==0 and all(i>j for i,j in zip(grid,grid[1:])),"Invalid timestep grid")
    return grid

@torch.no_grad()
def sample(model,x,mu,q,noise,a,scale,steps):
    # Only supplied query mask is visible, not original observation support.
    q=q.bool()
    r=torch.where(q,noise,torch.zeros_like(noise))
    grid=step_grid(steps)
    for t,s in zip(grid,grid[1:]):
        ts=torch.full((len(x),),t,device=x.device,dtype=torch.long)
        v=model(x,mu,q,r,ts)
        A=a[t].sqrt();B=(1-a[t]).sqrt()
        r0=A*r-B*v
        eps=B*r+A*v
        r=torch.where(q,a[s].sqrt()*r0+(1-a[s]).sqrt()*eps,torch.zeros_like(r))
    # Nonnegative physical projection only at final output; no upper cap.
    z=(mu+scale*r).clamp_min(0)
    # exact physical known values are overlaid separately using the supplied
    # original observation array, not log roundtrip; return Q values here.
    return torch.where(q,torch.expm1(z),torch.zeros_like(z))

@torch.no_grad()
def reconstruct_query(model,base,known_flux,known_mask,query_mask,noise,a,scale,steps):
    """Deployment interface: only known observations and a requested query.
    All arrays BCHW (one channel); coordinates are the fixed corpus grid.
    NaN outside known/query denotes undefined, not a predicted physical zero.
    """
    k=known_mask.bool();q=query_mask.bool()
    p.require(known_flux.shape==k.shape==q.shape==noise.shape and k.ndim==4 and
              k.shape[1:]==(1,80,96),"Query shape")
    p.require(not bool((k&q).any().item()) and bool(q.flatten(1).any(1).all().item()),"Query overlap or empty")
    p.require(bool(k.flatten(1).any(1).all().item()),"No known observation")
    g=torch.where(k,known_flux,torch.zeros_like(known_flux))
    p.require(bool(torch.isfinite(g).all().item()) and bool((g>=0).all().item()),"Known flux invalid")
    coord=torch.as_tensor(b.COORDS,device=g.device,dtype=g.dtype).unsqueeze(0).expand(len(g),-1,-1,-1)
    x=torch.cat((torch.log1p(g),k.to(g.dtype),coord),1)
    pred=sample(model,x,base(x),q,noise,a,scale,steps)
    p.require(bool(torch.isfinite(pred).all().item()),"Nonfinite query prediction")
    return torch.where(k,g,torch.where(q,pred,torch.full_like(g,float("nan"))))

def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str,parts)).encode()).digest()[:8],"little")%(2**63-1)

def fixed_noise(cases,width,draw,shape):
    return torch.stack([torch.randn(shape,generator=torch.Generator().manual_seed(stable_seed(SEED,"eval",case,int(w),draw)))
                        for case,w in zip(cases,width)])

def probability_metrics(samples,truth,q):
    # samples: [M,H,W] float64, truth [H,W]. Empirical ensemble CRPS.
    z=samples[:,q];y=truth[q];m=len(z)
    p.require(np.isfinite(z).all() and (z>=0).all() and m>=2,"Invalid samples")
    absolute=np.mean(np.abs(z-y),axis=0)
    pair=np.sum(np.sort(z,axis=0)*(2*np.arange(1,m+1)-m-1)[:,None],axis=0)
    crps=absolute-pair/m**2
    fair=absolute-pair/(m*(m-1))
    lo,hi=np.quantile(z,[.1,.9],axis=0)
    # Signed grid differences; joint structure diagnostic via variogram score.
    la=q[1:]&q[:-1];ml=q&np.roll(q,-1,axis=1)
    zd=np.concatenate([(samples[:,1:]-samples[:,:-1])[:,la],(np.roll(samples,-1,axis=2)-samples)[:,ml]],axis=1)
    yd=np.concatenate([(truth[1:]-truth[:-1])[la],(np.roll(truth,-1,axis=1)-truth)[ml]])
    vs=float(np.mean((np.mean(np.abs(zd)**.5,axis=0)-np.abs(yd)**.5)**2)) if len(yd) else None
    ans={"crps":float(crps.mean()),"fair_crps":float(fair.mean()),"coverage80":float(((y>=lo)&(y<=hi)).mean()),"width80":float((hi-lo).mean()),
         "spread":float(z.std(0).mean()),"variogram":vs}
    for name,mask in (("zero",y==0),("weak",(y>0)&(y<1)),("strong",y>=1)):
        ans["crps_"+name]=float(crps[mask].mean()) if mask.any() else None
        ans["coverage80_"+name]=float(((y>=lo)&(y<=hi))[mask].mean()) if mask.any() else None
        ans["width80_"+name]=float((hi-lo)[mask].mean()) if mask.any() else None
    return ans

def probabilistic_aggregate(rows):
    result={}
    for w in ("all",0,1,2):
        by=defaultdict(list)
        for r in rows:
            if w=="all" or r["width"]==w:by[r["case"]].append(r)
        keys=[k for k in rows[0] if k not in ("case","width")]
        rec={"acquisitions":len(by),"sectors":sum(map(len,by.values()))}
        for k in keys:
            v=[np.mean([r[k] for r in rr if r[k] is not None]) for rr in by.values() if any(r[k] is not None for r in rr)]
            rec[k]=float(np.mean(v)) if v else None;rec[k+"_eligible_acquisitions"]=len(v)
        result[str(w if w=="all" else b.WIDTHS[w])]=rec
    return result

@torch.no_grad()
def evaluate(model,base,items,device,a,scale,steps,draws,verbose=False):
    model.eval();base.eval();rows={"C1":[],"ensemble_mean":[],"mean_member_metrics":[],"iid_residual_mean":[]};prob=[];degenerate=[];iid_prob=[]
    start=time.perf_counter()
    for batch,(x,y,q,cases,width) in enumerate(exp.loader(items)):
        x=x.to(device);qt=q.to(device);mu=base(x)
        raw=mu.cpu().numpy().astype(np.float64);c1=np.expm1(raw)
        ensemble=[];iid=[]
        for j in range(draws):
            noise=fixed_noise(cases,width,j,tuple(q.shape[1:])).to(device)
            pred=sample(model,x,mu,qt,noise,a,scale,steps)
            ensemble.append(pred.cpu().numpy().astype(np.float64))
            iid.append(torch.where(qt,torch.expm1((mu+scale*noise).clamp_min(0)),torch.zeros_like(mu)).cpu().numpy().astype(np.float64))
        ens=np.stack(ensemble);iid=np.stack(iid)
        for i,case in enumerate(cases):
            yy=y[i,0].numpy().astype(np.float64);qq=q[i,0].numpy().astype(bool);v=ens[:,i,0]
            p.require(np.isfinite(v).all(),"Nonfinite ensemble")
            tag=dict(case=case,width=int(width[i]))
            rows["C1"].append(dict(**tag,**b.metrics(c1[i,0],yy,qq)))
            rows["ensemble_mean"].append(dict(**tag,**b.metrics(v.mean(0),yy,qq)))
            members=[b.metrics(z,yy,qq) for z in v]
            mean={k:float(np.mean([r[k] for r in members if r[k] is not None])) if any(r[k] is not None for r in members) else None for k in members[0]}
            rows["mean_member_metrics"].append(dict(**tag,**mean))
            prob.append(dict(**tag,**probability_metrics(v,yy,qq)))
            iv=iid[:,i,0]
            rows["iid_residual_mean"].append(dict(**tag,**b.metrics(iv.mean(0),yy,qq)))
            iid_prob.append(dict(**tag,**probability_metrics(iv,yy,qq)))
            degenerate.append(dict(**tag,**probability_metrics(np.stack([c1[i,0],c1[i,0]]),yy,qq)))
        if verbose and (batch+1)%10==0:print("Sampling batch",batch+1,flush=True)
    return {"point":{k:b.aggregate(v) for k,v in rows.items()},"probabilistic":probabilistic_aggregate(prob),
            "degenerate_C1":probabilistic_aggregate(degenerate),"iid_residual_probability":probabilistic_aggregate(iid_prob),
            "contrast_mean_C1":exp.contrast(rows["ensemble_mean"],rows["C1"]),
            "seconds":time.perf_counter()-start,"draws":draws,"steps":steps},rows,prob,degenerate,iid_prob

def calibrate(base,train,device):
    train.epoch=OFFSET-1;indices=exp.sample_indices(len(train),min(CAL_N,len(train)),9,0)
    ss=0.;n=0;ids=[]
    with torch.no_grad():
        for x,y,q,case,_ in DataLoader(Subset(train,indices),batch_size=BS,shuffle=False):
            z=base(x.to(device)).cpu();r=(torch.log1p(y)-z)[q]
            ss+=float(r.double().square().sum());n+=r.numel();ids.extend(case)
    p.require(n>0 and math.isfinite(ss),"Invalid residual calibration")
    rms=math.sqrt(ss/n)
    return {"scale":max(.05,rms),"raw_rms":rms,"target_pixels":n,"case_ids":ids,
            "method":"training-only RMS of frozen-C1 log residual, pixel weighted; floor .05"}

def load_data(args,report,review):
    _,old=b.load_manifest(args.data_root,report);new=exp.load_expanded(args.expanded_root)
    tr=[(args.data_root,r) for r in old["train"]]+[(args.expanded_root,r) for r in new if r["role"]=="train"]
    vr={"2007":[(args.data_root,r) for r in old["validation"]],
        "2015":[(args.expanded_root,r) for r in new if r["role"]=="validation"]}
    refs=tr+vr["2007"]+vr["2015"]
    p.require(len(tr)==29145 and [len(v) for v in vr.values()]==[4895,4924] and len({r["case"] for _,r in refs})==len(refs)
              and len({r["source"] for _,r in refs})==len(refs),"Corpus identity/count differs")
    if args.smoke:
        tr=tr[:4]+tr[4429:4433];vr={y:v[:4] for y,v in vr.items()}
    else:
        for y,v in vr.items():
            index={r["case"]:(root,r) for root,r in v}
            vr[y]=[index[k] for k in review["selection_case_ids"][y]]
            p.require(len(vr[y])==288,"Fixed validation selection size")
    def load(rows,training,label):
        out=[]
        for i,(root,r) in enumerate(rows,1):
            out.append(exp.compact(root,r,training))
            if i%2000==0 or i==len(rows):print("Verified",label,i,len(rows),flush=True)
        return out
    train=load(tr,True,"train");sel={y:load(v,False,y) for y,v in vr.items()}
    # Choose four fixed time-ordinal acquisitions per month within each
    # established 24/month selection cohort; no flux-based selection.
    small={y:v if args.smoke else b.val_subset(v,n=4) for y,v in sel.items()}
    report["data_counts"]={"train":len(train),"fixed_validation":{y:len(v) for y,v in sel.items()},
        "sampling_selection":{y:len(v) for y,v in small.items()}}
    report["selection_case_ids"]={y:[a[0]["case"] for a in v] for y,v in small.items()}
    report["final_case_ids"]={y:[a[0]["case"] for a in v] for y,v in sel.items()}
    return train,sel,small

def self_test():
    exp.self_test();torch.set_num_threads(2);torch.manual_seed(SEED)
    a=schedule();assert a[0]==1 and a[-1]==0 and torch.all(a[:-1]>a[1:])
    s=np.ones((80,96),bool);s[:5]=False;g=np.ones((80,96),np.float32);q=p.holdouts(s,"diff-test")[0][2]
    x,k=b.inputs(g,s,q);x=torch.from_numpy(x[None]);q=torch.from_numpy(q[None,None])
    y=torch.from_numpy(g[None,None]);base=b.UNet().eval()
    with torch.no_grad():mu=base(x)
    t=torch.tensor([T]);noise=torch.randn_like(y)
    r,v=noisy_target(y,mu,q,noise,a,t,.5)
    assert torch.equal(r,torch.where(q,noise,torch.zeros_like(noise)))
    A,B=coefficients(a,t);assert torch.allclose(A*r-B*v,torch.where(q,(torch.log1p(y)-mu)/.5,0.))
    changed=y.clone();changed[~q]=float("nan")
    rr,vv=noisy_target(changed,mu,q,noise,a,t,.5)
    assert torch.equal(r,rr) and torch.equal(v,vv)
    model=Denoiser();pred=model(x,mu,q,r,t);loss=masked_mse(pred,v,q);loss.backward()
    assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in model.parameters())
    assert (pred[~q]==0).all()
    z=sample(model,x,mu,q,noise,a,.5,4);assert torch.isfinite(z).all() and (z>=0).all() and (z[~q]==0).all()
    # exact known preservation, undefined outside K|Q
    kk=torch.from_numpy(k[None,None]);out=reconstruct_query(model,base,torch.where(kk,y,float("nan")),kk,q,noise,a,.5,4)
    assert torch.equal(out[kk],y[kk]) and torch.isnan(out[~(kk|q)]).all()
    v=np.array([[[0.]],[[2.]]]);pr=probability_metrics(v,np.array([[1.]]),np.ones((1,1),bool))
    assert abs(pr["crps"]-.5)<1e-12 and abs(pr["fair_crps"])<1e-12 and pr["coverage80"]==1
    print("Stage 9 CPU exact endpoint, v inversion, native unknown invariance, masked gradient, sampling, overlay and CRPS PASS")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true");ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--resume",action="store_true");ap.add_argument("--device",default="npu:0")
    ap.add_argument("--epochs",type=int,default=30)
    ap.add_argument("--data-root",type=Path,default=p.OUT/"5b_full_qc")
    ap.add_argument("--expanded-root",type=Path,default=p.OUT/"6a_expanded_corpus")
    ap.add_argument("--stage7-result",type=Path,default=p.OUT/"stage7_loss_train/stage7_loss_summary.json")
    ap.add_argument("--stage8-result",type=Path,default=p.OUT/"stage8_film_train/stage8_film_summary.json")
    ap.add_argument("--output-root",type=Path)
    args=ap.parse_args()
    if args.self_test:self_test();return
    p.require(args.epochs>=1,"Positive epoch budget")
    out=(args.output_root or p.OUT/("stage9_diffusion_smoke" if args.smoke else "stage9_diffusion_train")).resolve()
    roots=[p.ROOT,args.data_root.resolve(),args.expanded_root.resolve(),args.stage7_result.parent.resolve(),args.stage8_result.parent.resolve()]
    p.require(all(out!=r and r not in out.parents and out not in r.parents for r in roots),"Independent output")
    if args.resume:p.require(out.is_dir(),"No run directory")
    else:out.mkdir(parents=True,exist_ok=False)
    import fcntl
    lock=(out/"run.lock").open("a");fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    dest=out/"stage9_diffusion_summary.json";statefile=out/"training_state.pth"
    config={"script_sha256":p.sha(Path(__file__)),"helpers":{m.__name__:p.sha(Path(m.__file__)) for m in (p,b,exp,identity)},
            "stage7_sha256":S7_SHA,"stage8_sha256":S8_SHA,"base_checkpoint_sha256":BASE_CKPT,"device":args.device,"epochs":args.epochs,"smoke":args.smoke,
            "data_root":str(args.data_root.resolve()),"expanded_root":str(args.expanded_root.resolve()),
            "stage7_result":str(args.stage7_result.resolve()),"stage8_result":str(args.stage8_result.resolve())}
    report={"stage":"9.1-9.2","status":"running","config":config,"reserved_years_opened":False,"seed":SEED,
            "history":[],"errors":[],"policy":{"condition":"known K log flux/mask/coordinates + frozen C1 log estimate + explicit Q",
            "state":"only Q has noisy residual; U outside K|Q has no label or sampled value",
            "diffusion":"cosine alpha_bar, T=200, exact alpha_bar[T]=0, v prediction, masked MSE",
            "sampler":"deterministic DDIM update with independent Gaussian initial fields, final nonnegative projection, no upper cap",
            "selection":"epoch 1, every 5 epochs and final, 48 acquisitions/year, 8 draws 20 steps; min equal-year empirical CRPS",
            "final":"fixed 288 acquisitions/year, 16 draws 20 steps, no independent testing",
            "stochastic_control":"independent Gaussian log residual with same training-only RMS and final nonnegative projection, same noise fields",
            "training":"AdamW lr 2e-4 wd1e-4, cosine eta_min1e-6, FP32 clip1, batch16",
            "limitation":"query-only observed-support benchmark, not validated complete global maps; Q may encode swath geometry"}}
    previous=None
    if args.resume:
        previous=json.loads(dest.read_text());p.require(previous["config"]==config,"Resume configuration differs; report preserved")
        report=previous.copy();report["status"]="running";report["errors"]=[];report.pop("traceback",None)
    try:
        ckpt=args.stage7_result.parent/"C1/best_structure.pth"
        p.require(p.sha(args.stage7_result)==S7_SHA and p.sha(args.stage8_result)==S8_SHA and p.sha(ckpt)==BASE_CKPT,"Reviewed fingerprints differ")
        review=json.loads(args.stage7_result.read_text());s8=json.loads(args.stage8_result.read_text())
        p.require(review["status"]=="loss_ablation_complete" and s8["status"]=="film_ablation_complete" and
            not review["errors"] and not s8["errors"] and review["reserved_years_opened"] is False and s8["reserved_years_opened"] is False,"Development gate")
        for m in (p,b,exp,identity):p.require(config["helpers"][m.__name__]==review["config"]["helpers"][m.__name__],"Frozen helper differs")
        p.write_json(dest,report)
        tr,sel,small=load_data(args,report,review)
        torch.set_num_threads(4);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
        if args.device.startswith("npu"):
            import torch_npu
            torch.npu.set_device(args.device);torch.npu.manual_seed_all(SEED)
        elif args.device.startswith("cuda"):torch.cuda.set_device(args.device);torch.cuda.manual_seed_all(SEED)
        device=torch.device(args.device);a=schedule().to(device)
        base=b.UNet().to(device);base.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True)["model"],strict=True)
        base.eval();base.requires_grad_(False)
        report["frozen_C1"]={y:b.aggregate(b.evaluate(base,exp.loader(v),device)) for y,v in sel.items()}
        if not args.smoke:
            for y in sel:p.require(abs(report["frozen_C1"][y]["all"]["rmse"]-review["selection_results"][y]["C1_structure"]["all"]["rmse"])<=5e-5,"Frozen C1 reproduction differs")
        train=b.Samples(tr,True)
        cal=previous["calibration"] if previous is not None and "calibration" in previous else calibrate(base,train,device)
        report["calibration"]=cal;scale=cal["scale"];p.require(math.isfinite(scale) and scale>=.05,"Invalid scale")
        model=Denoiser().to(device);report["parameters"]=sum(v.numel() for v in model.parameters())
        epochs=1 if args.smoke else args.epochs;steps=4 if args.smoke else PILOT_STEPS
        select_draws=2 if args.smoke else SELECT_DRAWS
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-6)
        done=updates=presentations=0;best=None;history=[]
        if args.resume and statefile.is_file():
            state=torch.load(statefile,map_location="cpu",weights_only=True)
            p.require(state["config"]==config and state["scale"]==scale,"Resume state differs")
            model.load_state_dict(state["model"],strict=True);opt.load_state_dict(state["optimizer"]);sch.load_state_dict(state["scheduler"])
            done=state["done"];updates=state["updates"];presentations=state["presentations"];best=state["best"];history=state["history"]
        elif args.resume:p.require(not report["history"],"Missing training state")
        p.write_json(dest,report)
        for i in range(done,epochs):
            train.epoch=OFFSET+i;model.train();total=0.;count=0
            lr=float(opt.param_groups[0]["lr"])
            order=exp.sample_indices(len(tr),len(tr),9,i+1)
            for j,(x,y,q,_,_) in enumerate(DataLoader(Subset(train,order),batch_size=BS,shuffle=False,num_workers=0)):
                rng=torch.Generator().manual_seed(stable_seed(SEED,"train",i,j))
                t=torch.randint(1,T+1,(len(x),),generator=rng).to(device)
                noise=torch.randn(y.shape,generator=rng).to(device)
                x=x.to(device);y=y.to(device);q=q.to(device).bool()
                with torch.no_grad():mu=base(x)
                r,v=noisy_target(y,mu,q,noise,a,t,scale)
                opt.zero_grad(set_to_none=True);loss=masked_mse(model(x,mu,q,r,t),v,q)
                p.require(bool(torch.isfinite(loss).item()),"Nonfinite diffusion loss")
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                p.require(bool(torch.isfinite(norm).item()),"Nonfinite gradient")
                opt.step();updates+=1;presentations+=len(x);count+=len(x);total+=float(loss.item())*len(x)
            sch.step();done=i+1
            rec=dict(epoch=done,updates=updates,presentations=presentations,train_v_mse=total/count,lr=lr,next_lr=float(opt.param_groups[0]["lr"]))
            if done%5==0 or done==epochs or done==1:
                print("Sampling selection at epoch",done,flush=True)
                scores={y:evaluate(model,base,v,device,a,scale,steps,select_draws)[0] for y,v in small.items()}
                score=float(np.mean([v["probabilistic"]["all"]["crps"] for v in scores.values()]))
                p.require(math.isfinite(score),"Nonfinite CRPS")
                rec.update(validation=scores,balanced_crps=score)
                if best is None or score<best["selection_rmse"]:
                    best=exp.snapshot(model,"diffusion",done,updates,score);best["selection_metric"]="equal_year_CRPS"
            history.append(rec);report["history"]=history
            report["completed_epochs"]=done;report["optimizer_updates"]=updates;report["sample_presentations"]=presentations
            exp.atomic_save(dict(config=config,scale=scale,done=done,updates=updates,presentations=presentations,history=history,best=best,
                model=exp.cpu_tree(model.state_dict()),optimizer=exp.cpu_tree(opt.state_dict()),scheduler=sch.state_dict()),statefile)
            p.write_json(dest,report)
            print(f"epoch {done}/{epochs} updates={updates} v-MSE={total/count:.6f} CRPS={rec.get('balanced_crps')}",flush=True)
        p.require(done==epochs and updates==epochs*math.ceil(len(tr)/BS) and presentations==epochs*len(tr) and best is not None,"Budget mismatch")
        best.update(residual_scale=scale,base_checkpoint_sha256=BASE_CKPT,alpha_bar=schedule(),sampling_steps=steps)
        exp.atomic_save(best,out/"best.pth");report["checkpoint_sha256"]=p.sha(out/"best.pth")
        report["best_epoch"]=best["index"];report["best_selection_crps"]=best["selection_rmse"]
        model.load_state_dict(best["model"],strict=True);report["final_validation"]={}
        with (out/"final_per_sector.jsonl").open("w") as stream:
            for y,items in sel.items():
                print("Final ensemble evaluation",y,flush=True)
                score,rows,prob,degenerate,iid_prob=evaluate(model,base,items,device,a,scale,steps,2 if args.smoke else FINAL_DRAWS,True)
                # Preserve original interpolation comparison on the same query masks.
                plain=b.baselines(items)
                score["interpolation"]=b.aggregate(plain["periodic_interpolation"])
                score["contrast_mean_interpolation"]=exp.contrast(rows["ensemble_mean"],plain["periodic_interpolation"])
                report["final_validation"][y]=score
                for name,rr in {**rows,**plain,"ensemble_probability":prob,"degenerate_C1_probability":degenerate,"iid_residual_probability":iid_prob}.items():
                    for r in rr:stream.write(json.dumps(dict(year=y,method=name,**r),allow_nan=False)+"\n")
                stream.flush();p.write_json(dest,report)
        report["status"]="smoke_complete" if args.smoke else "diffusion_training_complete"
    except Exception as exc:
        import traceback
        report["status"]="blocked";report["errors"].append(type(exc).__name__+": "+str(exc));report["traceback"]=traceback.format_exc()
    finally:p.write_json(dest,report)
    print("Return only:",dest,report["status"],flush=True)
    if report["status"]=="blocked":raise SystemExit(2)

if __name__=="__main__":main()
