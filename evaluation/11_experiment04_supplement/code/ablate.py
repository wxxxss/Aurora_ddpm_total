# 轨迹恢复的输入消融
# 方法　固定相同轨道及缺口，构造观测和基线对照，检查并打包各方案预测。
# 图件　本程序不单独绘图，关联结果见 figures/supp/（Exp4_Supp_Fig01_Trajectory_Recovery.png, Exp4_Supp_Fig02_Trajectory_Skill.png, Exp4_Supp_Fig03_OVATION_Structural_Gain.png, Exp4_Supp_Fig04_Observation_Contribution.png）。
# 来源　paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/supplementary/code/ablate.py

"""Run from supplementary: python -B code/ablate.py freeze, test, main 0..3, extra 0..3, pack."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/supplementary/code/ablate.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import sys,hashlib,json,time,subprocess
from pathlib import Path
import numpy as np
L=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(L.parent/'code'))
import evaluate_metrics as v
a=v.a
tmp=L/'.tmp'
dest=L/'predictions'/'supplement.npz'
meta=v.read(v.H)
data=dict(np.load(v.Z))
cases=meta['cases']
ids=[i for i,r in enumerate(cases) if r['tier']=='strict']
W=[2,4,6,8,12]
orig=np.load(v.P)
def old(i,w,k):
    if k in 'YSO':return data[k][i]
    j=meta['jobs'].index([i,w,'A3'])
    return orig[f'{j}_{k}']
def masks(i,w):
    j=v.W.index(w)
    return data['K'][i,j],data['Q'][i,j]
def regions(i,w,zone):
    n=2 if zone=='core' else w
    return masks(i,n)[1],cases[i]['center'],n
def runs(ok):
    return [r for r in np.split(np.flatnonzero(ok),np.where(np.diff(np.flatnonzero(ok))>1)[0]+1) if len(r)]
def frozen():
    assert len(ids)==23 and meta['draws']==920
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==meta['commit']=='c10cb5b534ff3f58f239d003115bdb3ae263dd77'
    assert all(a.sha(v.E/k)==h for k,h in meta['checksums'].items())
    assert np.array_equal(data['lat'],v.lat) and np.array_equal(data['mlt'],v.mlt)
    assert a.sha(v.C[0])==a.EXPECTED_CKPT['conditional'] and a.sha(v.N[0])==v.b.EXPECTED_NORMALIZER
    d3=v.read(v.D/'results/stage3_summary.json')
    print('stage3',sorted(set(x['arm'] for x in d3['rows'])))
    assert not set(x['seed'] for x in d3['rows'] if 'seed' in x)&set(cases[i]['seed'] for i in ids)
    candidates=[]; strength={}
    for i in ids:
        y=data['Y'][i];s=data['S'][i]
        assert np.array_equal(s,np.isfinite(y))
        for w in W:
            k,q=masks(i,w)
            assert not (k&q).any() and np.array_equal(k,s&~v.gap(cases[i]['center'],w))
            assert np.array_equal(q,s&v.gap(cases[i]['center'],w,True))
        q,c,n=regions(i,8,'all')
        t,prof,full=v.bins(y,q,c,n)
        ok=full&(prof.max(0)>=.2)
        seg=max(runs(ok),key=len,default=[])
        if i!=4 and len(seg)>=4:
            candidates.append((len(seg),float(np.ptp(t[seg])),float(q.mean()),-i))
        strength[i]=(float(np.sqrt((y[q].astype(float)**2).mean())),float(q.mean()))
    second=-max(candidates)[-1]
    chosen=[]
    for year in [2005,2006]:
        ordered=sorted((i for i in ids if cases[i]['year']==year),key=lambda i:strength[i][0])
        for block in np.array_split(ordered,3):
            chosen.append(int(max(block,key=lambda i:(strength[i][1],-i))))
    plan=dict(start=time.time(),base=meta['commit'],source=a.sha(v.H),input_sha=a.sha(v.Z),prediction_sha=a.sha(v.P),
       checkpoint=a.sha(v.C[0]),normalizer=a.sha(v.N[0]),schedule=meta['sampling'],orbit=[cases[i]['case'] for i in ids],
       ids=ids,seeds=[cases[i]['seed'] for i in ids],examples=[4,second],selected=chosen,
       selection='8h reference-only. Second case maximizes consecutive complete two-column profiles with mean-profile peak >=0.2 then latitude span. By year split 8h supported RMS into tertiles, take maximum coverage each (earliest tie).',
       extra_seeds=[20261201,20261202],epsilon=[.25,.1,.5],visibility=[0,.2],turn='two adjacent nonoverlap 1h increments with opposite signs and magnitudes >.25; same orientation within 0.5 h, one to one',
       distance=[0,5,10,15,20],bootstrap=5000,primary='core positive, widths 6,8,12. C-F trajectory and C-O,C-R,C-P,gain difference for centre and trajectory. Bonferroni simultaneous bootstrap 27 contrasts.')
    print('examples',plan['examples'],max(candidates),'stability',chosen,[strength[i] for i in chosen])
    (tmp/'plan.json').write_text(json.dumps(plan,indent=1))
    scores=[]
    for i in ids:
        q,c,n=regions(i,8,'core')
        preds={k:old(i,8,k) for k in 'CUOIR'}
        for z in v.measures(data['Y'][i],preds,q,c,n):
            mask=masks(i,1)[1]
            z.update(year=cases[i]['year'],one=np.sqrt(np.mean((preds[z['method']][mask].astype(float)-data['Y'][i][mask])**2)))
            scores.append(z)
    df=v.pd.DataFrame(scores)
    out=df.groupby(['method','year'])[['one','rmse','common_center_mae','common_trend_mae','iou']].mean().groupby(level=0).mean()
    print(out)
    assert np.allclose(out.loc['C'],[1.067,1.095,2.58,1.348,.246],atol=.0006)
    assert np.allclose(out.loc['I'],[1.074,1.104,4.959,2.113,.094],atol=.0006)
    (tmp/'audit.json').write_text(out.to_json())
def model(rank):
    oldmod=v.b.load_legacy()
    import torch,torch_npu
    dev=oldmod.choose_device('npu:'+str(rank%2))
    torch.npu.set_device(dev)
    net=oldmod.build_conditional_model(v.C[0],dev)
    norm=a.load_norm(v.N[0])[0]
    assert [oldmod.NUM_INFERENCE_STEPS,oldmod.N_SAMPLE,oldmod.JUMP_LENGTH,oldmod.JUMP_REPEATS]==[300,1,10,10]==meta['sampling']
    assert torch.__version__==meta['version']
    def draw(i,w,sd,P=False,perturb=False,trace=False):
        y=data['Y'][i]
        k=masks(i,w)[0]
        if P:k=np.zeros_like(k)
        source=np.where(k,y,98765.).astype('f') if perturb else y
        x=np.where(k,source,0.).astype('f')
        assert np.isfinite(x).all() and (not P or not x.any())
        h=hashlib.sha256();seq=[];chunk=[]
        def flush():
            if chunk:h.update(torch.cat(chunk,0).cpu().numpy().tobytes());chunk.clear()
        def record(f):
            def wrap(*args,**kw):
                z=f(*args,**kw)
                seq.append((f.__name__,sys._getframe(1).f_lineno,str(z.dtype),tuple(z.shape)))
                chunk.append(z.detach())
                if len(chunk)>=128:flush()
                return z
            return wrap
        pair=torch.randn,torch.randn_like
        if trace:torch.randn,torch.randn_like=map(record,pair)
        try:
            out=oldmod.run_conditional(net,dev,x,k,data['solar'][i],norm,sd)
            flush()
        finally:torch.randn,torch.randn_like=pair
        v.verify(y,k,out)
        assert out.shape==(80,96) and out.dtype==np.float32 and out[~k].max()<=8.94054
        return out,[len(seq),hashlib.sha256(str(seq).encode()).hexdigest(),h.hexdigest()]
    return draw
def check():
    assert (tmp/'audit.json').exists()
    i=4;sd=cases[i]['seed']
    start=time.time();fn=model(0)
    c,trace=fn(i,8,sd,trace=True)
    print('C replay',abs(c-old(i,8,'C')).max(),trace)
    assert np.array_equal(c,old(i,8,'C')) and trace[0]>10000
    ch,_=fn(i,8,sd,perturb=True)
    assert np.array_equal(c,ch)
    p,noises=fn(i,8,sd,True,trace=True)
    print('P',noises)
    assert trace==noises
    other=model(1)
    altered,tr=other(i,12,sd,True,True,True)
    print('P cross-device; width and flux changed',abs(p-altered).max(),tr)
    assert tr==trace and np.array_equal(p,altered)
    c2,_=other(i,12,sd)
    print('C 12h',abs(c2-old(i,12,'C')).max())
    assert np.array_equal(c2,old(i,12,'C'))
    (tmp/'gate.json').write_text(json.dumps(dict(trace=trace,orbit=cases[i]['case'],calls=5,seconds=time.time()-start,torch='2.2.0',status='pass')))
def queue(plan,phase):
    if phase=='main':return [(i,0,0,cases[i]['seed']) for i in ids]
    return [(i,w,r,sd) for r,sd in enumerate(plan['extra_seeds'],1) for i in plan['selected'] for w in [0,8,12]]
def key(i,w,r,sd):return f'e{i}_w{w}_r{r}'
def worker(phase,rank):
    assert v.read(tmp/'gate.json')['status']=='pass'
    plan=v.read(tmp/'plan.json')
    if phase=='extra':assert all((tmp/(key(*j)+'.npz')).exists() for j in queue(plan,'main'))
    fn=model(rank)
    for job in queue(plan,phase)[rank::4]:
        i,w,r,sd=job;path=tmp/(key(*job)+'.npz')
        if path.exists():continue
        start=time.time()
        p,_=fn(i,w or 8,sd,P=w==0)
        temp=path.with_suffix('.new.npz')
        np.savez_compressed(temp,p=p,job=job,t=[start,time.time()])
        temp.replace(path)
        print(job,time.time()-start,flush=True)
def pack():
    plan=v.read(tmp/'plan.json');out={};times=[]
    for job in queue(plan,'main')+queue(plan,'extra'):
        name=key(*job)
        with np.load(tmp/(name+'.npz')) as z:
            assert np.array_equal(z['job'],job)
            out[name]=z['p'];times.append(z['t'])
    times=np.array(times)
    plan.update(audit=v.read(tmp/'audit.json'),test=v.read(tmp/'gate.json'),count=len(out),
      wall=times[:,1].max()-times[:,0].min(),compute=np.diff(times,axis=1).sum(),time_by_phase=[float(t[:,1].max()-t[:,0].min()) for t in [times[:23],times[23:]]],
      convention='w0=P reused over widths; w8/12=extra C. r0=original paired seed, r1,r2 additional. masks by reference to verified parent inputs.npz.')
    print(plan['count'],plan['wall'],plan['compute'],plan['time_by_phase'])
    assert len(out)==59 and not dest.exists()
    np.savez_compressed(tmp/dest.name,**out,meta=json.dumps(plan),times=times)
    with np.load(tmp/dest.name) as z:assert all(np.array_equal(z[k],x) for k,x in out.items())
    (tmp/dest.name).replace(dest)
if __name__=='__main__':
    tmp.mkdir(exist_ok=True)
    act=sys.argv[1]
    if act in ('main','extra'):worker(act,int(sys.argv[2]))
    else:dict(freeze=frozen,test=check,pack=pack)[act]()
