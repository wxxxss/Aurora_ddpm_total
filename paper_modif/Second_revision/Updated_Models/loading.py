"""Separately measure single warm filesystem reads and checkpoint setup, excluding sampling."""
from common import *
from train import device,build_model,load_file
import torch,time,os
dev=device(os.environ.get('REVIEW_DEVICE','npu:1'))
clock=time.perf_counter
torch.npu.synchronize()
out={}
for k,y in years.items():
    out[k]={}
    start=clock()
    a=dict(np.load(C/k/'input.npz'))
    out[k]['read_npz_34']=clock()-start
    for m in modes:
        path=A/f'{y}_{m}/best.pt'
        assert digest(path)==read(C/k/(m+'.json'))['sha256']
        start=clock();st=load_file(path);read_sec=clock()-start
        start=clock();net=build_model(m,dev);net.load_state_dict(st['model_state_dict']);net.eval()
        torch.npu.synchronize()
        out[k][m]=[read_sec,clock()-start]
        del net,st
print(out)
write(B/'load.json',out)
