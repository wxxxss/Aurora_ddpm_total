"""Only new matched interventions, extensions and synchronized single-image benchmarks."""
from common import *
import torch,time,os
from train import device,build_model,load_file,seed_all,PROTOCOL
dev=device(os.environ.get('REVIEW_DEVICE','npu:1'))
def sync():torch.npu.synchronize()
def run(k,m,action):
    year=years[k];rows,a=check(k)
    meta=read(C/k/(m+'.json'));path=A/f'{year}_{m}/best.pt'
    assert digest(path)==meta['sha256']
    st=load_file(path);assert digest(path)==meta['sha256']
    assert st['norm']==read(A/f'cache/{year}.json')['norm'] and st['year']==year and st['epoch']==69 and st['mode']==m and st['protocol']==PROTOCOL
    model=build_model(m,dev);model.load_state_dict(st['model_state_dict']);model.eval()
    norm=st['norm'];w=norm['omni'];z=norm['aurora'];del st
    def tensor(x):return torch.tensor(x,dtype=torch.float32,device=dev)
    def inputs(y,v,wind):
        x=tensor(((np.log1p(np.where(v,y,0))-z['min'])/z['range'])[:,None])
        return x,tensor(v[:,None]),tensor((wind-w['min'])/w['range']) if m==modes[0] else None
    def sample(args):
        return model.sample(*args,num_inference_steps=120,j=10,r=3)
    x=a['truth'];v=a['known'];wind=a['wind']
    if action=='time':
        statsfile=B/(k+'_'+m+'_time.json')
        if statsfile.exists():return
        args=inputs(x[4:5],v[4:5],wind[4:5])
        path=model.sampling_path(120,j=10,r=3)
        counts=[0,0];orig=model.add_noise
        def fwd(mod,inp,out):counts[0]+=1
        def noise(*args,**kwargs):
            counts[1]+=1
            return orig(*args,**kwargs)
        handle=model.generator.register_forward_hook(fwd)
        model.add_noise=noise
        seed_all(722,dev);sample(args);sync()
        handle.remove();model.add_noise=orig
        assert counts[0]==counts[1]==sum(j<i for i,j in zip(path,path[1:]))
        elapsed=[]
        for i in range(10):
            seed_all(9010+i,dev);sync();start=time.perf_counter()
            sample(args);sync();elapsed.append(time.perf_counter()-start)
        info=dict(device=torch.npu.get_device_name(),seconds=elapsed,mean=np.mean(elapsed),sd=np.std(elapsed,ddof=1),calls=counts,jumps=len(path)-1-counts[0],params=sum(p.numel() for p in model.parameters()),precision=str(next(model.parameters()).dtype),torch=torch.__version__)
        print(k,m,info,flush=True);write(statsfile,info);return
    if action=='sensitivity':
        jobs={}
        if k=='ssusi':
            from extensions import central
            for extra,job in enumerate(['central','central_ext']):
                ids,u=central(extra)
                print(job,ids,flush=True)
                mask=u['known'].copy()
                mask[np.setdiff1d(np.arange(len(mask)),ids)]=False
                jobs[job]=(u['truth'],mask,u['wind'])
                if not extra and m==modes[0]:
                    a0=read(B/'ssusi_wind.json')
                    jobs['central_S']=(u['truth'],mask,np.r_[wind[:4],wind[4:][a0['permutation']]])
                    jobs['central_M']=(u['truth'],mask,np.broadcast_to(a0['mean'],wind.shape))
        elif m==modes[0]:
            gv=guard(v,rows)
            w0=read(B/'polar_wind.json')
            jobs['guard_S']=(x,gv,np.r_[wind[:4],wind[4:][w0['permutation']]])
            jobs['guard_M']=(x,gv,np.broadcast_to(w0['mean'],wind.shape))
    elif action=='extra':
        p=B/(k+'_extra.npz')
        if not p.exists():return
        u=np.load(p);jobs={'extra':(u['truth'],u['known'],u['wind'])}
    else:
        jobs={}
        if k=='polar':jobs['guard']=(x,guard(v,rows),wind)
        if m==modes[0]:
            perm=np.random.default_rng(3706).permutation(30)
            dest=np.arange(34);dest[4+perm]=4+np.roll(perm,1)
            ids=np.load(A/f'cache/train_{year}.npy')
            avg=sw[ids].mean(0,dtype=float)
            jobs['shuffle']=(x,v,wind[dest])
            jobs['fixed']=(x,v,np.broadcast_to(avg,wind.shape))
            write(B/(k+'_wind.json'),dict(permutation=dest[4:]-4,mean=avg))
    for job,(y,mask,wind) in jobs.items():
        mask=mask.copy()
        if job not in ('extra','central_ext'):mask[:4]=False
        args=inputs(y,mask,wind)
        for seed in seeds:
            p=B/f'{k}_{job}_{m}_{seed}.npy'
            if p.exists():continue
            seed_all(seed,dev)
            out=sample(args).cpu().numpy()[:,0]
            out=np.expm1(out*z['range']+z['min'])
            assert np.isfinite(out).all() and np.allclose(out[mask],y[mask],atol=5e-5)
            out[mask]=y[mask]
            np.save(p,out if job in ('extra','central_ext') else out[4:])
            print(time.ctime(),p.name,flush=True)
for task in sys.argv[1:]:
    for sat in years:
        for mode in modes:
            if task=='main' and sat=='ssusi' and mode==modes[1]:continue
            run(sat,mode,task)
print('finished')
