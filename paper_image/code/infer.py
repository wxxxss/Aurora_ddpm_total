"""Matched-noise inference on paired holdouts. Run under the project's Ascend environment."""
from catalog import *
import torch,hashlib,sys,time,os
from train import device,load_file,build_model,seed_all,PROTOCOL
dev=device(os.environ.get('FIG_DEVICE','npu:1'))
def sha(p):
    with open(p,'rb') as f:
        h=hashlib.sha256()
        for s in iter(lambda:f.read(4194304),b''):h.update(s)
    return h.hexdigest()
@torch.no_grad()
def infer(key,year,mode,seed=8711):
    d=C/key
    path=A/f'{year}_{mode}/best.pt'
    src=sha(path)
    state=load_file(path)
    assert state['protocol']==PROTOCOL and state['year']==year and state['mode']==mode and sha(path)==src
    model=build_model(mode,dev)
    model.load_state_dict(state['model_state_dict'],strict=True)
    model.eval()
    q=state['norm'];w=q['omni'];a=q['aurora']
    spec=dict(year=year,mode=mode,checkpoint=str(path),epoch=state['epoch']+1,loss=state['val_loss'],sha256=src,protocol=state['protocol'],input=sha(d/'input.npz'),steps=120,j=10,r=3,seed=seed)
    if seed!=8711:
        ref=json.loads((d/(mode+'.json')).read_text())
        assert ref['sha256']==src and ref['input']==spec['input']
        mode=mode+'_'+str(seed)
    del state
    u=np.load(d/'input.npz')
    known=u['known']; y=u['truth']
    def to(x):return torch.tensor(x,dtype=torch.float32,device=dev)
    x=to(((np.log1p(np.nan_to_num(y))-a['min'])/a['range'])[:,None])
    wind=to((u['wind']-np.array(w['min']))/np.array(w['range'])) if model.generator.conditional else None
    start=time.time()
    results={}
    for tag,v in [('observed',known),('prior',np.zeros_like(known))]:
        seed_all(spec['seed'],dev)
        print(key,mode,tag,flush=True)
        out=model.sample(x,to(v[:,None]),wind,num_inference_steps=spec['steps'],j=spec['j'],r=spec['r'])
        arr=np.expm1(out[:,0].float().cpu().numpy()*a['range']+a['min'])
        assert np.isfinite(arr).all() and np.allclose(arr[v],y[v],atol=5e-5)
        arr[v]=y[v]
        results[tag]=arr
        print('time',round(time.time()-start,1),'range',arr[~v].min(),arr[~v].max(),flush=True)
    tmp=d/(mode+'.tmp.npz')
    np.savez(tmp,**results)
    tmp.replace(d/(mode+'.npz'))
    (d/(mode+'.json')).write_text(json.dumps(spec,indent=2))
    print('done',key,mode,flush=True)
for seed in ([8712,8713,8714,8715] if "replicate" in sys.argv else [8711]):
 for k,y in [('polar',1997),('ssusi',2006)]:
    if len(sys.argv)>1 and k!=sys.argv[1] and 'replicate' not in sys.argv:continue
    for mode in ['conditional','unconditional']:infer(k,y,mode,seed)
