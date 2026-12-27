"""Scoring and matched contrasts. No observations outside the original holdout enter the score."""
from common import *
from maps import interpolate
from scipy.interpolate import griddata
import pandas as pd, warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
def signed(y,o,v):
    # Experiment 04 R, Model_Diagnostic/stage4_domain_diagnostic.interp_signed
    r,c=np.where(v);w=v.shape[1]
    pts=np.c_[np.tile(r,3),np.r_[c-w,c,c+w]]
    q=np.stack(np.where(~v),1)
    d=np.tile(y[v].astype(float)-o[v].astype(float),3)
    z=griddata(pts,d,q,method='linear')
    bad=~np.isfinite(z)
    if bad.any():z[bad]=griddata(pts,d,q[bad],method='nearest')
    res=y.copy();res[~v]=np.maximum(0,o[~v]+z)
    return res
def edges(y,q):
    v=q[1:]&q[:-1];h=q&np.roll(q,-1,axis=1)
    return np.abs(np.r_[np.diff(y,axis=0)[v],(y-np.roll(y,-1,axis=1))[h]])
def center(y,q,c):
    # paper_image/maps.py profile_arrays, pair columns beginning at the gap edge.
    a=np.where(q,y,np.nan)[b][:,gapcol(c)].astype(float).reshape(b.sum(),16,2)
    f=np.nanmean(a,axis=2);total=np.nansum(f,0)
    ctr=np.nansum(f*lat[b,None],axis=0)/np.maximum(total,1.e-9)
    ctr[(total<1.e-5)|(np.isfinite(f).sum(0)<8)]=np.nan
    return ctr,np.nanmax(f,axis=0)
def corr(a,d,eps=1.e-8):
    if len(a)<4 or min(np.std(a),np.std(d))<eps:return np.nan
    return np.corrcoef(a,d)[0,1]
def score(y,z,q,c):
    t=y[q].astype(float);a=z[q].astype(float);e=a-t
    assert np.isfinite(e).all() and (a>=0).all()
    t0,strength=center(y,q,c);p0,_=center(z,q,c)
    good=np.isfinite(t0+p0)
    pairs=good[1:]&good[:-1]
    strong=good&(strength>=.2)
    cc=corr(t0[strong],p0[strong],.05)
    grad=edges(y,q).mean()
    return dict(n=len(t),mae=abs(e).mean(),rmse=np.sqrt(np.mean(e*e)),bias=e.mean(),r=corr(t,a),
        center=np.mean(abs(t0[good]-p0[good])),bins=good.sum(),cr=cc,crbins=strong.sum() if np.isfinite(cc) else 0,
        trend=np.mean(abs(np.diff(p0-t0)[pairs])),links=pairs.sum(),
        peak=a.max()/t.max() if t.max()>0 else np.nan,peakerr=abs(a.max()-t.max()),
        grad=edges(z,q).mean()/grad if grad>0 else np.nan,
        highbias=e[t>=5].mean() if np.any(t>=5) else np.nan)
def arr(k,job,mode):
    return np.stack([np.load(B/f'{k}_{job}_{mode}_{s}.npy') for s in seeds])
def baseline(y,v,o):
    assert np.isfinite(y[v]).all()
    l=interpolate(y,v)
    r=signed(y,o,v)
    # A second geometry check uses the exact same interpolator as the spatial baseline.
    p=np.maximum(o+interpolate(y.astype(float)-o,v),0.)
    return dict(O=o,I=l,R=r,T=p)
def cases(k,extra=False,central=False):
    if extra:
        rows=read(B/f'{k}_extra.json')
        u=np.load(B/f'{k}_extra.npz')
        pred={name:arr(k,'extra',m) for name,m in zip('CU',modes)}
    else:
        rows,u=check(k);rows=rows[4:];u={name:v[4:] for name,v in u.items()}
        pred={}
        for name,m in zip('CU',modes):
            for key,post in [('observed',''),('prior','0')]:
                pred[name+post]=np.stack([np.load(C/k/(tag(m,s)+'.npz'))[key][4:] for s in seeds])
        for name,job in [('S','shuffle'),('M','fixed')]:pred[name]=arr(k,job,modes[0])
        if k=='polar':
            gv=guard(u['known'],rows)
            guardpred={name:arr(k,'guard',m) for name,m in zip('CU',modes)}
            for key in 'SM':guardpred[key]=arr(k,'guard_'+key,modes[0])
    if central:
        from extensions import central as restrict
        ids,cu=restrict(extra)
        job='central_ext' if extra else 'central'
        if not extra:
            ids=np.array(ids)-4
            cu={n:z[4:] for n,z in cu.items()}
        for key in ('C','U','S','M'):
            if key not in pred:continue
            p=arr(k,job if key in 'CU' else job+'_'+key,modes[int(key=='U')])
            pred[key][:,ids]=p[:,ids]
        u=cu
    data=[];stats=[]
    for j,row in enumerate(rows):
        y=u['truth'][j];v=u['known'][j];o=u['ref'][j];c=row['c']
        mask=np.isfinite(y)&~v&b[:,None]
        assert not v[:,gapcol(c)].any() and np.array_equal(np.where(v,y,o)[mask],o[mask])
        src=np.isfinite(y);q=src&b[:,None]
        grp=row.get('group','main')
        if central:grp='central_'+grp
        prefix=dict(sat=k,utc=row['utc'],kp=kp(row['t']))
        info=dict(centre=c,dt_seconds=int((row['t']+150)//300)*300-row['t'],**prefix,group=grp,coverage=src.mean(),after=v.mean(),original_band=q[b].mean(),rest_band=v[b].mean(),n=mask.sum(),bins=np.isfinite(center(y,mask,c)[0]).sum())
        for field,xx in [('signal',y[q]),('edges',edges(y,q)),('hidden',y[mask]),('hidgrad',edges(y,mask))]:
            for quant,value in zip(['mean','p50','p95','p99'],[np.mean(xx),*np.percentile(xx,[50,95,99])]):info[field+'_'+quant]=value
        stats.append(info)
        base=baseline(y,v,o)
        for scope in ([grp,'trim','guard'] if k=='polar' and not extra else [grp]):
            h=mask.copy()
            if scope=='trim':h[:,gapcol(c)[[0,-1]]]=False
            if scope=='guard':
                assert not np.any((np.roll(h,1,1)|np.roll(h,-1,1))&gv[j])
                bases=baseline(y,gv[j],o)
                methods={**guardpred,**{n:pred[n] for n in ('C0','U0')}}
            else:
                bases=base;methods=pred
            for method,z in bases.items():
                data.append(dict(**prefix,group=scope,model=method,seed=0,**score(y,z,h,c)))
            for method,model in methods.items():
                if scope=='trim' and method in ('M','S'):continue
                pp=model[:,j]
                other=methods.get({'C':'C0','U':'U0','M':'C','S':'C'}.get(method))
                for sd,z in enumerate(pp):
                    item=dict(**prefix,group=scope,model=method,seed=seeds[sd],**score(y,z,h,c))
                    if other is not None:
                        delta=z[h]-other[sd,j][h]
                        item.update(change_abs=abs(delta).mean(),change_rms=np.sqrt(np.mean(delta**2)))
                    data.append(item)
                if scope in ('main','guard','central_main') and method in ('C','U'):
                    centers=np.array([center(z,h,c)[0] for z in pp])
                    data.append(dict(**prefix,group=scope,model=method+'5',seed=-1,**score(y,pp.mean(0),h,c),
                        pix_sd=np.std(pp[:,h],0,ddof=1).mean(),lat_sd=np.nanmean(np.nanstd(centers,0,ddof=1))))
    return pd.DataFrame(data),pd.DataFrame(stats)
def export(x,p):
    x.to_csv(p,index=False,float_format='%.8g')
if __name__=='__main__':
    for k,ex,ct in [('ssusi',True,False),('polar',False,False),('ssusi',False,False),('ssusi',True,True),('ssusi',False,True)]:
        key=k+('_extra' if ex else '')+('_central' if ct else '')
        f,d=cases(k,ex,ct)
        export(f,B/(key+'.csv'));export(d,B/(key+'_desc.csv'));print(key,len(f),flush=True)
