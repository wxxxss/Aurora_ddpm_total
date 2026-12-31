# 实验 4 配对预测
# 方法　验证输入和权重，对同一缺口运行条件与无条件模型、OVATION、空间插值和残差插值，打包预测。
# 图件　本程序不单独绘图，关联结果见 figures/exp_skill/（Exp4_Fig02_Multiscale_Reconstruction_Skill.png, Exp4_Fig03_Auroral_Morphology_and_Trajectory.png, Exp4_Fig04_Structural_and_Energetic_Evaluation.png）。
# 来源　paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/code/run_experiment.py

"""Run with python -Bu code/run_experiment.py test, then worker 0, worker 1, pack.
Use Ascend toolkit set_env.sh, torch environment, cwd=experiment root.
Single sample per model and event, no batch or precision change."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/code/run_experiment.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

from prepare import *
import os
T=E/'.tmp'
P=R/'predictions.npz'
def fields(data,job):
    i,w,g=job
    j=W.index(w)
    Y,S,O,G,Q=[data[x][i] for x in ['Y','S','O','G','Q']]
    y=Y if g in ('A3','band') else O
    k={'A1':~G[j],'A2':S&~G[j],'A3':S&~G[j],'band':S&~Q[j]}[g]
    assert k.sum()>=20 and not np.any(k&Q[j]) and np.isfinite(y[k]).all()
    return y,k,O
def verify(y,k,p):
    assert np.isfinite(p).all() and (p>=0).all() and np.array_equal(y[k],p[k])
def network(device):
    old=b.load_legacy()
    import torch,torch_npu
    print('versions',torch.__version__,torch_npu.__version__,torch.npu.device_count(),flush=True)
    dev=old.choose_device('npu:'+str(device))
    torch.npu.set_device(dev)
    assert [old.NUM_INFERENCE_STEPS,old.N_SAMPLE,old.JUMP_LENGTH,old.JUMP_REPEATS]==m['sampling']
    assert [a.sha(p) for p in C]==list(a.EXPECTED_CKPT.values())
    assert [a.sha(p) for p in N]==[m['normalizers'][name]['identity']['sha256'] for name in ('conditional','unconditional')]
    models=[old.build_conditional_model(C[0],dev),old.build_unconditional_model(C[1],dev)]
    norms=[a.load_norm(p)[0] for p in N]
    def predict(n,y,k,i,sd):
        x=np.where(k,y,0.).astype('f')
        if n==0:p=old.run_conditional(models[n],dev,x,k,data['solar'][i],norms[n],sd)
        else:p=old.run_unconditional(models[n],dev,x,k,norms[n],sd)
        verify(y,k,p)
        return p
    return old,predict
def simple(old,y,k,O,g):
    x=np.where(k,y,0.).astype('f')
    p={'I':old.interpolation_baseline(x,k,~k)}
    if g in ('A3','band'):
        p['R']=d.residual_baseline(x,O,k,~k)
        if g=='A3':p['O']=np.where(k,x,O)
    for v in p.values():verify(y,k,v)
    return p
def test():
    old,predict=network(0)
    y,S,O,target=data['Y'][0],data['S'][0],data['O'][0],data['historical_target']
    k=S&~target
    out={}
    for l,method in zip('CUOIR',d.METHODS):
        tic=time.time()
        p=predict('CU'.index(l),y,k,0,2036) if l in 'CU' else simple(old,y,k,O,'A3')[l]
        score=float(old.compute_metrics(y,p,target)['rmse']) if l!='R' else b.metrics(y,p,target)['rmse']
        out[l]=[score,m['test'][method],time.time()-tic]
        print(l,out[l],flush=True)
        assert abs(score-m['test'][method])<1e-7
    m['reproduction']=out
    m['version']=old.torch.__version__
    print('historical passed')
    i,w,g=m['jobs'][2]
    assert g=='A3'
    y,k,O=fields(data,(i,w,g))
    changed=np.where(k,y,np.float32(98765))
    sd=m['cases'][i]['seed']
    for n in [0,1]:
        p=predict(n,y,k,i,sd)
        p2=predict(n,changed,k,i,sd)
        print('perturb',n,np.max(abs(p-p2)))
        assert np.array_equal(p,p2)
    x=simple(old,y,k,O,g)
    for key,v in simple(old,changed,k,O,g).items():assert np.array_equal(x[key],v)
    m['perturbation']='A3 first event 1h, all methods identical'
    m['tested']=time.time()
    save(m)
    print('PASS')
def worker(rank,mode='forward'):
    assert m.get('tested')
    old,predict=network(rank)
    queue=[j for j,job in enumerate(m['jobs']) if (j+job[0])%2==rank]
    # Optional second stream per idle card uses the opposite end of the queue.
    # Leave at least 12 unseen jobs in between, then let the forward stream finish.
    # Optional additional disjoint streams start at the midpoint and work outward.
    # Forward is the sole owner of any leftover interval. No changes to network calls.
    mid=len(queue)//2
    sequence={'forward':queue,'reverse':queue[::-1],'left':queue[:mid][::-1],'right':queue[mid:]}[mode]
    for j in sequence:
        job=m['jobs'][j]
        pos=queue.index(j)
        if mode!='forward':
            ahead=queue[pos+1:pos+13] if mode=='right' else queue[max(0,pos-12):pos]
            if len(ahead)<12 or any((T/f'job{x:03}.npz').exists() for x in ahead):break
        path=T/f'job{j:03}.npz'
        # Synchronize forward catch-up with any in-flight optional worker.
        import fcntl
        with (T/f'job{j:03}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if path.exists():
                with np.load(path) as z:assert z['identity'].item()==m['input_sha'] and np.array_equal(z['job'],np.array(job))
                continue
            i,w,g=job
            start=time.time()
            y,k,O=fields(data,job)
            p={}
            for n,key in enumerate('C' if g=='band' else 'CU'):
                p[key]=predict(n,y,k,i,m['cases'][i]['seed'])
            elapsed=time.time()-start
            p.update(simple(old,y,k,O,g))
            tmp=path.with_suffix('.part.npz')
            np.savez_compressed(tmp,identity=m['input_sha'],job=np.array(job),start=start,elapsed=elapsed,finish=time.time(),**p)
            tmp.replace(path)
            print(j,job,round(elapsed,2),time.strftime('%F %T'),flush=True)
    print('worker complete',rank)
def pack():
    assert not P.exists()
    out={}; times=[]
    for j,job in enumerate(m['jobs']):
        y,k,O=fields(data,job)
        with np.load(T/f'job{j:03}.npz') as z:
            assert z['identity'].item()==m['input_sha'] and np.array_equal(z['job'],np.array(job))
            for name in dict(A1='CUI',A2='CUI',A3='CUOIR',band='CIR')[job[2]]:
                pred=z[name]
                verify(y,k,pred)
                if name!='O':out[f'{j}_{name}']=pred
            times.append([float(z[s]) for s in ['start','elapsed','finish']])
    # Direct O is exactly where(K,Y,O); K_band=S & ~Q; K_A1=~G. Store once.
    np.savez_compressed(T/P.name,**out,times=times)
    with np.load(T/P.name) as z:
        assert all(np.array_equal(z[k],v) for k,v in out.items())
    (T/P.name).replace(P)
    m.update(prediction_sha=a.sha(P),runtime=max(t[2] for t in times)-min(t[0] for t in times),
        sampling_seconds=sum(t[1] for t in times),storage='job index_method. O=where(K,Y,O). A1 K=~G; A2/A3 K=K; band K=S&~Q. Q columns indexed by widths, incl cores. times=start,elapsed,finish')
    save(m)
    print(len(out),P.stat().st_size,m['runtime'],m['sampling_seconds'])
if __name__=='__main__':
    T.mkdir(exist_ok=True)
    m=read(H)
    assert a.sha(Z)==m['input_sha']
    data=dict(np.load(Z))
    if sys.argv[1]=='test':test()
    elif sys.argv[1]=='worker':worker(int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'forward')
    elif sys.argv[1]=='pack':pack()
