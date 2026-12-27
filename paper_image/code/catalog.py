"""Match direct northern support to the nearest valid 5-minute OVATION training grid."""
from pathlib import Path
import numpy as np, datetime as dt, re, json
R=Path(__file__).resolve().parents[2]
D=Path('/home/docker/data/private/AuroraData')
A=D/'ovation_ddpm_runs/annual_1997_2006_Crgl9rF4'
C=D/'paper_image'
F=R/'paper_image'
lat=np.linspace(50,90,80); mlt=np.arange(96)*.25
b=(lat>=60)&(lat<=80)
ticks=np.load(A/'cache/ticks.npy')
idx={int(t):i for i,t in enumerate(ticks) if t>0}
sw=np.load(A/'cache/solar.npy',mmap_mode='r')
ov=np.load(A/'cache/log_flux.npy',mmap_mode='r')
def utc(t):return dt.datetime.utcfromtimestamp(float(t))
def match(t):
    i=idx.get(int((t+150)//300)*300)
    if i is None or abs(ticks[i]-t)>150:return
    return i
def polar():
    for p in sorted((R/'data/polar/processed_aacgm').glob('*1997*80x96.npz')):
        z=np.load(p)
        t=z['time_utc'].astype('int64')/1000
        q=z['quality'];cv=z['coverage']
        e=z['energy_flux'];mask=z['valid_mask'];n=z['n_obs']
        assert np.array_equal(np.isfinite(e),mask) and e.shape[1:]==(80,96)
        # Weighted, periodic rebinning from cell centres to the OVATION lattice.
        rows=np.round((z['mlat']-50)*79/40).astype(int)
        cols=z['mlt']*4
        def remap(x):
            a=np.empty_like(x)
            a[rows]=x
            assert len(set(rows))==80 and np.allclose(cols%1,.5)
            return a+np.roll(a,1,axis=1)
        prev=-1
        for j in np.flatnonzero((q==0)&(cv>.12)):
            i=match(t[j])
            if i is None or i==prev:continue
            prev=i
            w=n[j].astype(float)
            cnt=remap(w)
            # Do not add support over the unobserved side of an edge.
            y=remap(np.nan_to_num(e[j])*w)/np.maximum(cnt,1)
            y[(w==0)|(np.roll(w,1,axis=1)==0)]=np.nan
            yield t[j],i,y,str(p),int(j)
def ssusi():
    import netCDF4 as nc
    files=sorted((D/'real_aurora_data_ssusi/f16/2006').glob('*/*aurora*.nc'))
    for j,p in enumerate(files):
        d=int(p.parent.name)
        if not (d<=45 or d>=320 or d%10==0):continue
        with nc.Dataset(p) as f:
            f.set_auto_mask(False)
            ut=f['UT_N'][:].astype(float)
            valid=(ut>0)&(ut<=24)
            if valid.sum()<2000:continue
            start=dt.datetime.strptime(re.search(r'2006\d{3}T\d{6}',p.name)[0],'%Y%jT%H%M%S')
            sec=(start-dt.datetime(1970,1,1)).total_seconds()
            rel=(ut[valid]*3600-sec+43200)%86400-43200
            delta=np.median(rel)
            if not (-60<delta<6300):continue
            t=sec+delta
            i=match(t)
            if i is None:continue
            la,lt,v=[f[k][:][valid] for k in ['LATITUDE_GEOMAGNETIC_GRID_MAP','MLT_GRID_MAP','ENERGY_FLUX_NORTH_MAP']]
            ok=(la>=50)&(la<=90)&(lt>=0)&(lt<=24)&np.isfinite(v)&(v>=0)&(v<1e20)
            bins=np.rint((la[ok]-50)*79/40).astype(int)*96+np.floor(lt[ok]*4+.5).astype(int)%96
            cnt=np.bincount(bins,minlength=7680)
            y=np.bincount(bins,weights=v[ok],minlength=7680)/np.maximum(cnt,1)
            y[cnt==0]=np.nan
            yield t,i,y.reshape(80,96),str(p),-1
def scan(key,it):
    meta=[];images=[]
    for t,i,y,p,j in it():
        v=np.isfinite(y)
        if v[b].mean()<.11:continue
        vals=y[b][v[b]]
        if np.max(vals)>1e4 or np.sum(vals>.2)<15:continue
        meta.append(dict(t=float(t),id=i,path=p,j=j,utc=str(utc(t)),wind=sw[i].tolist(),cov=v.mean(),band=v[b].mean(),p95=np.percentile(vals,95),p99=np.percentile(vals,99),peak=float(vals.max()),signal=float((vals>1).sum())))
        images.append(y.astype('f'))
        if len(meta)%250==0:print(key,len(meta),utc(t),flush=True)
    print(key,len(meta),flush=True)
    (C/(key+'.json')).write_text(json.dumps(meta))
    np.save(C/(key+'.npy'),np.stack(images))
if __name__=='__main__':
    scan('polar',polar)
    scan('ssusi',ssusi)
