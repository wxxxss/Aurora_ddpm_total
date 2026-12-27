"""Preselect illustration cases and paired 8 h holdouts using only observations and drivers."""
from catalog import *
def gap(c):
    return np.broadcast_to(((mlt-c+12)%24-12>=-4)&((mlt-c+12)%24-12<4),(80,96))
def mask_info(y):
    v=np.isfinite(y)[b]
    f=np.where(v,np.minimum(y[b],10),0).sum(0)
    cnt=v.sum(0)
    choices=[]
    for c in np.arange(0,24,.5):
        g=gap(c)[0]
        if cnt[~g].sum()<220 or cnt[g].sum()<260 or f[~g].sum()<25:continue
        # Both sides must have measured support. Prefer broad support within the gap.
        score=np.sqrt(cnt[g].sum()*cnt[~g].sum())*(.3+np.mean(cnt[g]>18))
        choices.append((score,c))
    return max(choices,default=(0,None))[1]
def prepare(key,yr):
    meta=json.loads((C/(key+'.json')).read_text()); im=np.load(C/(key+'.npy'),mmap_mode='r')
    rng=np.random.default_rng(20261227)
    rows=[];images=[];known=[];ref=[]
    def add(j,kind,c=None):
        a=dict(meta[j],kind=kind,c=c,source_index=int(j))
        i=a['id']; y=np.array(im[j]); v=np.isfinite(y)
        if c is not None:v=v&~gap(c)
        rows.append(a);images.append(y);known.append(v);ref.append(np.expm1(ov[i]))
    def choose(mode):
        pool=[]
        for j,x in enumerate(meta):
            bx,by,bz,v,p=x['wind']
            if mode=='quiet' and not (v<=360 and p<3 and bz>=-3):continue
            if mode=='strong' and not (v>=580 and bz<-1):continue
            if mode=='data' and not (x['cov']>(.57 if key=='polar' else .16)):continue
            if mode!='data' and key=='polar' and not .19<x['cov']<.36:continue
            if x['peak']>70:continue
            o=np.expm1(ov[x['id']])
            score=np.sqrt(o.max())*(1+np.log1p(x['p95']))*(1-x['cov'])**1.3
            if mode=='data':score=(o.mean()**.4)*x['band']*np.log1p(min(x['p95'],9))
            if key=='polar' and mode=='data':score=-abs(x['t']-np.datetime64('1997-01-10T19:06:01','s').astype(int))
            pool.append((score,j))
        return max(pool)[1]
    for mode in ['data','quiet','strong']:add(choose(mode),mode)
    ids=np.load(A/f'cache/val_{yr}.npy')
    # A bright validation example from a different year, never from an annual train split.
    ii=rng.choice(ids,512,replace=False)
    val=np.expm1(ov[ii])
    s=val[:,b].mean((1,2))
    i=int(ii[np.argmin(abs(s-np.percentile(s,91)))])
    y=np.expm1(ov[i]);c=21.
    rows.append(dict(kind='ovation',t=int(ticks[i]),utc=str(utc(ticks[i])),id=i,c=c,wind=sw[i].tolist(),cov=1.0))
    known.append(~gap(c));images.append(y);ref.append(y)
    # Equal sample counts per Polar day. SSUSI uses one orbit per distinct day.
    used=set()
    for day in rng.permutation(sorted({x['utc'][:10] for x in meta})):
        accepted=[]
        for j in rng.permutation([i for i,x in enumerate(meta) if x['utc'].startswith(day)]):
            x=meta[j]
            if x['band']<.21 or x['p99']<.45 or any(abs(x['t']-t)<5400 for t in accepted):continue
            cc=mask_info(im[j])
            if cc is None:continue
            add(j,'holdout',float(cc));accepted.append(x['t']);used.add(day)
            if len(accepted)==(3 if key=='polar' else 1):break
        if len(rows)>=34:break
    assert len(rows)>=24
    for x in rows:x['driver_utc']=str(utc(ticks[x['id']]))
    print(key,len(rows)-4,'days',len(used))
    for x in rows[:4]:print(x['kind'],x.get('source_index'),x['utc'],x['wind'],x['cov'])
    out=C/key;out.mkdir(exist_ok=True)
    (out/'cases.json').write_text(json.dumps(rows,indent=2))
    np.savez(out/'input.npz',truth=images,known=known,ref=ref,wind=[x['wind'] for x in rows])
if __name__=='__main__':
    import sys
    for k,y in [('polar',1997),('ssusi',2006)]:
        if len(sys.argv)<2 or k==sys.argv[1]:prepare(k,y)
