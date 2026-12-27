"""Independent activity and year checks. No predicted flux enters the selection."""
from common import *
import netCDF4 as nc
from prepare import mask_info,gap
from aurora_v3.scripts.generate_ovation import read as read_chunk
from functools import lru_cache
# Prefer an explicit F16 input root. The original catalog also identifies this directory.
import os
f16=Path(os.getenv('F16_ROOT') or Path(read(C/'ssusi/cases.json')[0]['path']).parents[2])
start=int(np.datetime64('1996-01-01','s').astype(int))
folder=D/'ovation_data/1996_2016/continuous'/read(A/'cache/1997.json')['run']
@lru_cache(4)
def chunk(n):return read_chunk(folder/f'{n:08d}.npz')
def driver(t):
    tick=int((t+150)//300)*300
    if tick in idx:return np.expm1(ov[idx[tick]]),sw[idx[tick]]
    div,r=divmod((tick-start)//300,256)
    z,info=chunk(div*256)
    row=info['rows'][r]
    if row['valid']:
        assert info['run']==folder.name and row['driver']['ticks']==[tick]
        return z[r],np.array(row['driver']['solar'][0],'f')
def ss(path,central=False):
    sec=(dt.datetime.strptime(re.search(r'20\d{5}T\d{6}',path.name)[0],'%Y%jT%H%M%S')-dt.datetime(1970,1,1)).total_seconds()
    with nc.Dataset(path) as f:
        f.set_auto_mask(False)
        ut=f['UT_N'][:].astype(float)
        valid=(ut>0)&(ut<=24)
        if valid.sum()<2000:return
        rel=(ut[valid]*3600-sec+43200)%86400-43200
        delta=np.median(rel)
        if not -60<delta<6300:return
        if central:valid[valid]=np.abs(rel-delta)<=1800
        la,lt,v=[f[k][:][valid] for k in ['LATITUDE_GEOMAGNETIC_GRID_MAP','MLT_GRID_MAP','ENERGY_FLUX_NORTH_MAP']]
        ok=(la>=50)&(la<=90)&(lt>=0)&(lt<=24)&np.isfinite(v)&(v>=0)&(v<1e20)
        bins=np.rint((la[ok]-50)*79/40).astype(int)*96+np.floor(lt[ok]*4+.5).astype(int)%96
        cnt=np.bincount(bins,minlength=7680)
        y=np.bincount(bins,weights=v[ok],minlength=7680)/np.maximum(cnt,1)
        y[cnt==0]=np.nan
        return sec+delta,y.reshape(80,96).astype('f'),np.percentile(rel-delta,[0,100])
def eligible(y):
    q=y[b];s=q[np.isfinite(q)]
    if len(s)<.21*q.size or np.sum(s>.2)<15 or np.max(s)>1.e4 or np.percentile(s,99)<.45:return
    return mask_info(y)
def record(t,y,c,name):
    v=np.isfinite(y)
    h=gap(c)
    return dict(t=float(t),utc=str(utc(t)),c=float(c),source=name,kp=kp(t),tick=int((t+150)//300)*300,n=int((v&h)[b].sum()),rest=int((v&~h)[b].sum()),kind='holdout')
def save(k,items):
    if not items:return
    rows,y=zip(*items);v=np.array([np.isfinite(z)&~gap(r['c']) for r,z in items])
    o,w=zip(*(driver(r['t']) for r in rows))
    write(B/(k+'_extra.json'),rows)
    np.savez(B/(k+'_extra.npz'),truth=y,known=v,ref=o,wind=w)
    print(k,len(rows),[r['utc'][:13] for r in rows],flush=True)
def polar():
    base=read(C/'polar/cases.json')[4:]
    done={r['utc'][:10] for r in base if kp(r['t'])>5}
    pool={}
    y=np.load(C/'polar.npy',mmap_mode='r')
    for i,r in enumerate(read(C/'polar.json')):
        if kp(r['t'])<=5 or r['utc'][:10] in done:continue
        c=eligible(y[i])
        if c is None:continue
        a=record(r['t'],y[i],c,Path(r['path']).name)
        pool.setdefault(r['utc'][:10],[]).append((a,y[i]))
    save('polar',[max(v,key=lambda z:min(z[0]['n'],z[0]['rest'])) for v in pool.values()])
def ssusi():
    val=np.sort(ticks[np.load(A/'cache/val_2006.npy')])
    main={r['utc'][:10] for r in read(C/'ssusi/cases.json')[4:]}
    files={y:sorted((f16/str(y)).glob('*/*aurora*.nc')) for y in (2005,2006)}
    def st(p):return (dt.datetime.strptime(re.search(r'20\d{5}T\d{6}',p.name)[0],'%Y%jT%H%M%S')-dt.datetime(1970,1,1)).total_seconds()
    paths={y:[(st(p),p) for p in ll] for y,ll in files.items()}
    chosen=[]
    def select(year,intervals,group,exclude):
        res=[]
        for i,p in paths[year]:
            if not any(i+6300>=x and i<x+10800+60 for x in intervals):continue
            a=ss(p)
            if a is None:continue
            t,y,span=a
            if not any(x<=t<x+10800 for x in intervals):continue
            if utc(t).year!=year or str(utc(t))[:10] in exclude:continue
            if year==2005 and abs(val-t).min()<=3600:continue
            c=eligible(y)
            if c is None or driver(t) is None:continue
            r=record(t,y,c,p.name)
            r.update(group=group,span=span.tolist())
            res.append((r,y))
        return max(res,key=lambda z:min(z[0]['n'],z[0]['rest']),default=None)
    high=[int(np.datetime64('2006','s').astype(int))+10800*i for i,q in enumerate(K['2006']) if q>15]
    events=[]
    for t in high:
        if not events or t-events[-1][-1]>=48*3600:events.append([])
        events[-1].append(t)
    taken=set(main)
    for event in events:
        r=select(2006,event,'high',taken)
        if r:chosen.append(r);taken.add(r[0]['utc'][:10])
    print('high',len(events),len(chosen),flush=True)
    for r,_ in chosen.copy():
        # Nearest quiet date at the same UT block, at least 24 h from any high block.
        t=int(r['t']//10800)*10800
        for j in range(1,46):
            got=False
            for x in (t-j*86400,t+j*86400):
                if utc(x).year!=2006 or kp(x)>3 or min(abs(x-h) for h in high)<=86400 or str(utc(x))[:10] in taken:continue
                pair=select(2006,[x],'control',taken)
                if pair:
                    chosen.append(pair);taken.add(pair[0]['utc'][:10]);got=True;break
            if got:break
    for month in range(1,13):
        # Independent selection per month, excluding any validation timestamps within one hour.
        for day in (15,16,17,18,19,20):
            t=int(np.datetime64(f'2005-{month:02d}-{day}','s').astype(int))
            r=select(2005,t+np.arange(8)*10800,'cross',taken)
            if r:chosen.append(r);taken.add(r[0]['utc'][:10]);break
    save('ssusi',chosen)
if __name__=='__main__':polar();ssusi()
def central(extra):
    if extra:
        rows=read(B/'ssusi_extra.json')
        a=dict(np.load(B/'ssusi_extra.npz'))
    else:rows,a=check('ssusi')
    x=a['truth'].copy()
    ids=[]
    for i,r in enumerate(rows):
        if r['kind']!='holdout':continue
        p=next((f16/r['utc'][:4]).glob('*/'+r['source'])) if extra else Path(r['path'])
        t,z,span=ss(p,True)
        assert abs(t-r['t'])<1e-5
        if not np.array_equal(x[i],z,equal_nan=True):
            ids.append(i)
            x[i]=z
    v=np.array([np.isfinite(z)&~gap(r['c']) if i in ids else a['known'][i] for i,(r,z) in enumerate(zip(rows,x))])
    return ids,dict(a,truth=x,known=v)
