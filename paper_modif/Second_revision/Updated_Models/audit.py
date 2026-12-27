"""Trace all main frames, calibration products and driver times. No prediction is rerun."""
from common import *
from extensions import ss,chunk,start
import aurora_v3.io as io
import csv,collections
import os
HRO=Path(os.environ['OMNI_HRO2_5MIN'])
io.GENERATION=frozenset(range(1996,2017))
out={}
def train(year):
    ix=np.load(A/f'cache/train_{year}.npy');val=np.load(A/f'cache/val_{year}.npy')
    t=ticks[ix];vt=ticks[val];base=int(np.datetime64(str(year),'s').astype(int))
    assert not np.intersect1d(t,vt).size and len(set(t))==len(t)
    assert {utc(m).year for m in vt}.isdisjoint(years.values())
    assert {utc(m).year for m in t}=={year}
    full=np.arange(base,base+365*86400,300)
    mat,_=io.drivers(HRO,full,io.SOLAR)
    good=np.isfinite(mat).all(1)
    assert np.array_equal(t,full[good]) and np.array_equal(sw[ix],mat[good].astype('f'))
    kp3=np.array(K[str(year)])[(t-base)//10800]
    counts=np.zeros(120001,np.int64);total=0.;mx=0.;hi=np.zeros(5,np.int64)
    for j in range(0,len(ix),256):
        x=np.expm1(ov[ix[j:j+256]])
        counts+=np.bincount(np.rint(x.ravel()*10000).astype(int),minlength=len(counts))
        total+=x.sum(dtype=float);mx=max(mx,float(x.max()))
        hi+=[np.count_nonzero(x>th) for th in (0,1,5,10,40)]
    n=counts.sum()
    return dict(train=[str(utc(t.min())),str(utc(t.max())),len(t)],validation=[str(utc(vt.min())),str(utc(vt.max())),len(vt)],val_by_year=dict(collections.Counter(str(utc(m).year) for m in vt)),raw_complete=float(good.mean()),kp_minmax=[kp3.min()/3,kp3.max()/3],kp0to9_thirds=np.bincount(kp3,minlength=28),kp_0_2_4_5_9=np.histogram(kp3,[-1,7,13,16,28])[0],high=int((kp3>15).sum()),wind_min=sw[ix].min(0),wind_max=sw[ix].max(0),wind_mean=sw[ix].mean(axis=0,dtype=float),flux_n=int(n),flux_mean=total/n,median95_99=np.searchsorted(counts.cumsum(),np.array([.5,.95,.99])*n)/10000,maximum=mx,gt0_1_5_10_40=hi/n)
def case(k):
    rows,a=check(k);d=C/k
    hashes={};dur=[];pix=[];bound=[];shared=[]
    for i,r in enumerate(rows):
        if i==3:continue
        y=a['truth'][i]; w=a['wind'][i]; t=r['t']; tick=int(ticks[r['id']])
        direct,_=io.drivers(HRO,[tick],io.SOLAR)
        assert np.array_equal(w,direct[0].astype('f'))
        z,index=divmod((tick-start)//300,256)
        field,info=chunk(z*256)
        assert info['rows'][index]['driver']['ticks']==[tick] and np.allclose(field[index],a['ref'][i],rtol=1e-6,atol=1e-6)
        path=Path(r['path'])
        if path.name not in hashes:hashes[path.name]=digest(path)
        if k=='ssusi':
            t2,image,span=ss(path)
            assert abs(t2-t)<.00001 and np.array_equal(y,image,equal_nan=True)
            dur.append((span[1]-span[0])/60)
        if i>=4:
            q=np.isfinite(y)&~a['known'][i]&b[:,None];pix.append(q.sum())
            if k=='polar':
                l=gapcol(r['c']);v=a['known'][i]
                n=sum((q[:,h]&v[:,p%96]).sum() for h,p in [(l[0],l[0]-1),(l[-1],l[-1]+1)])
                shared.append(n);bound.append(q[:,l[[0,-1]]].sum())
    if k=='polar':
        for path in sorted(set(r['path'] for i,r in enumerate(rows) if i!=3)):
            z=np.load(path)
            assert np.array_equal(np.rint((z['mlat']-50)*79/40),np.arange(80))
            assert np.allclose(z['mlt']*4%1,.5)
            keep=z['valid_mask'];x=z['energy_flux'];n=z['n_obs']
            assert np.array_equal(np.isfinite(x),keep) and np.array_equal(keep,n>0)
            assert np.allclose(x,np.maximum(z['lbhl_R'],0)/110,equal_nan=True)
            for i,r in enumerate(rows):
                if i==3 or r['path']!=path:continue
                j=r['j'];v=keep[j];w=n[j].astype(float);f=np.nan_to_num(x[j])*w
                im=(f+np.roll(f,1,1))/np.maximum(w+np.roll(w,1,1),1)
                im[~(v&np.roll(v,1,1))]=np.nan
                assert z['quality'][j]==0 and z['time_utc'][j].astype('int64')/1000==r['t']
                assert np.array_equal(im.astype('f'),a['truth'][i],equal_nan=True)
    return dict(sources=hashes,n=int(sum(pix)),max_dt=max(abs(r['t']-ticks[r['id']]) for r in rows[4:]),zero=int((a['truth'][4:]==0).sum()),above40=int((a['truth'][4:]>40).sum()),shared_cols_cells=int(sum(shared)),boundary=int(sum(bound)),affected=int(np.count_nonzero(shared)),scan_minutes=np.percentile(dur,[0,50,100]) if dur else [],same_kp=int(sum(kp(r['t'])==kp(ticks[r['id']]) for r in rows[4:])))
for k,year in years.items():
    out[k]=dict(training=train(year),audit=case(k))
    print(k,{a:v for a,v in out[k]['audit'].items() if a!='sources'},flush=True)
    write(B/'audit.json',out)
if os.getenv('OPTIONAL_PHASE_CSV'):
    h=Path(os.environ['OPTIONAL_PHASE_CSV'])
    rows=[r for r in csv.DictReader(h.open()) if r['year']=='2005' and r['phase_sample']=='True' and r['method']=='conditional']
    out['R3-9']=[len(rows),min(r['utc'] for r in rows),max(r['utc'] for r in rows),np.mean([float(r['rmse']) for r in rows])]
    write(B/'audit.json',out)
    print('verified',out['R3-9'])
