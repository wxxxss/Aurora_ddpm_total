"""After get_kp, audit, extensions, run_new.py main time extra sensitivity, metrics, loading and annotate.
All confidence intervals resample UTC dates, preserving case pairing and equal frame weights.
"""
from metrics import *
from functools import lru_cache
key=['sat','group','utc','model']
metrics='mae rmse bias r center cr trend peak peakerr grad highbias change_abs change_rms pix_sd lat_sd'.split()
@lru_cache(64)
def weights(dates):
    day,i=np.unique([t[:10] for t in dates],return_inverse=True)
    n=len(day)
    ix=np.random.default_rng(761).integers(0,n,(10000,n))
    a=np.eye(n)[ix].sum(1)[:,i]
    return a/a.sum(1)[:,None]
def ci(x):
    return np.nanpercentile(x,[2.5,97.5])
def bycase(x):
    g=x.groupby(key)
    cols=g.mean(numeric_only=True).drop(columns='seed')
    for m in ('mae','rmse'):cols[m+'_sd']=g[m].std()
    for m in ('center','cr','trend','r'):cols[m+'_valid']=g[m].count()
    return cols.reset_index()
def pair(frame,scope):
    series={k:g.set_index('utc').sort_index() for k,g in frame.groupby('model')}
    for m in 'CU':
        for ref in ['O','I','R','T',m+'0']+(['U','S','M'] if m=='C' else []):
            if ref in series:yield from compare(series,m,ref,scope)
    if 'C0' in series:yield from compare(series,'C0','U0',scope)
def compare(series,m,ref,scope):
    for metric in 'mae rmse center trend peak peakerr grad cr r'.split():
        p=pd.concat([series[j][metric] for j in [m,ref]],axis=1).dropna()
        if not len(p):continue
        a,b=p.values.T
        w=weights(tuple(p.index))
        ratio=metric in ('peak','grad')
        sign=1 if metric in ('peak','grad','cr','r') else -1
        wins=np.sum(abs(a-1)<abs(b-1)) if ratio else np.sum(sign*(a-b)>0)
        d=a-b
        pct=sign*100*(a.mean()/b.mean()-1)
        l,h=ci(w@d);lo,hi=ci(sign*100*((w@a)/(w@b)-1))
        if metric in ('cr','r'):lo=hi=pct=np.nan
        yield dict(group=scope,model=m,ref=ref,metric=metric,n=len(a),wins=wins,a=a.mean(),b=b.mean(),delta=d.mean(),low=l,high=h,pct=pct,pct_low=lo,pct_high=hi)
def summary(g,scope):
    g=g.sort_values('utc')
    d=dict(cases=len(g),days=g.utc.str[:10].nunique(),kp_lo=g.kp.min(),kp_hi=g.kp.max(),pixels=g.n.sum())
    for j in metrics:
        v=g[j].dropna()
        if not len(v):continue
        d[j]=v.mean();d[j+'_n']=len(v)
        if j in ('peak','grad','highbias','mae','rmse','center','trend','cr','r','peakerr'):
            d[j+'_lo'],d[j+'_hi']=ci(weights(tuple(g.loc[v.index,'utc']))@v.values)
            d[j+'_median']=v.median()
        if j in ('mae','rmse'):
            d[j+'_between']=v.std()
            d[j+'_within']=g[j+'_sd'].mean()
    if scope=='main':
        dates=g.utc.str[:10].to_numpy()
        labels=np.unique(dates)
        rows=np.stack([np.flatnonzero(dates==q) for q in labels])
        indices=rows[np.random.default_rng(761).integers(0,len(rows),(10000,len(rows)))].reshape(10000,-1)
        for j in ('peak','grad'):
            v=g[j].to_numpy()
            d[j+'_med_lo'],d[j+'_med_hi']=ci(np.nanmedian(v[indices],1))
            d[j+'_below_one']=int((v<1).sum())
    for j in ['bins','links','crbins']:
        d[j]=g[j].sum()
    return d
def verify(k,f,paired):
    root=F/'code/records'
    a=read(root/(k+'_errors.json'))
    records=pd.read_csv(root/(k+'_paired.csv'))
    f=f[(f.group=='main')&(f.sat==k)].set_index(['utc','seed','model'])
    assert len(records)==600
    err=[]
    for t in records.itertuples():
        m='CU'[modes.index(t.model)]
        for method,z in [(m,t.with_observations),(m+'0',t.no_observations)]:
            r=f.loc[t.utc,t.seed,method]
            assert r.n==t.cells
            err.append(abs(r[t.metric.lower()]-z))
    assert max(err)<2e-6
    for j,metric in enumerate(['mae','rmse']):
        for i,m in enumerate('CU'):
            ref=m+"0"
            x=paired.query("sat==@k and group=='main' and model==@m and metric==@metric and ref==@ref").iloc[0]
            assert np.allclose([x.b,x.a],a['mean'][j][i],atol=2e-6)
            assert np.allclose([x.pct_low,x.pct_high],-np.array(a['change_ci'])[::-1,j,i],atol=.0001)
    return float(max(err))
files=['polar','ssusi','ssusi_extra','ssusi_central','ssusi_extra_central']
raw=pd.concat([pd.read_csv(B/(n+'.csv')) for n in files],ignore_index=True)
desc=pd.concat([pd.read_csv(B/(n+'_desc.csv')) for n in files],ignore_index=True)
case=bycase(raw)
export(case[~case.group.str.startswith('central')],B/'cases.csv')
summary_rows=[];paired=[]
def report(k,name,g):
    for m,h in g.groupby('model'):
        summary_rows.append(dict(sat=k,group=name,model=m,**summary(h,name)))
    if name in ('main','guard','trim','high','control','cross','central_main','central_high'):
        for rec in pair(g,name):paired.append(dict(sat=k,**rec))
for (k,name),g in case.groupby(['sat','group']):
    report(k,name,g)
    if name=='main':
        for typ,h in g.groupby(g.kp>5):
            report(k,'kp_gt5' if typ else 'kp_le5',h)
export(pd.DataFrame(summary_rows),U/'means.csv')
paired=pd.DataFrame(paired)
export(paired,B/'paired.csv')
# Release only aggregate primary contrasts, one row per endpoint and method pair.
main=paired.loc[(paired.group=='main')&paired.metric.isin(['mae','rmse','center','trend','grad','peak'])]
export(main,U/'comparisons.csv')
export(desc[~desc.group.str.startswith('central')],B/'support.csv')
report=read(B/'audit.json')
report.update(seeds=seeds,boot=dict(unit='UTC date',draws=10000,seed=761),
             models=dict(O='OVATION',I='polar-plane interpolation',R='periodic index residual',T='polar-plane residual',C='conditional',U='unconditional',C0='conditional prior',U0='unconditional prior',M='training mean',S='permuted wind',C5='conditional ensemble',U5='unconditional ensemble'),
             groups=dict(main='original holdouts',trim='exclude two boundary columns from scoring',guard='drop adjacent known columns on both sides',central='only observations within 30 min of original orbit time',high='Kp>5, one case per activity cluster',control='Kp<=3 at matched 3 h UT',cross='2005'),
             units='erg cm^-2 s^-1, degrees, hours of MLT, UTC. Ratio pct is relative increase. Error pct is reduction. Wins for ratios use absolute distance to 1. Delta = model - reference.',
             kp='GFZ Potsdam definitive Kp, https://doi.org/10.5880/Kp.0001 (CC BY 4.0), assigned by UTC start of 3 h interval')
for k,y in years.items():
    t=report[k]
    t['max_error_difference']=verify(k,raw,paired)
    print(k,t['max_error_difference'])
    t['audit'].pop('sources')
    t['load_seconds']=read(B/'load.json')[k]
    t['year']=read(A/f'cache/{y}.json')
    for field in ('identity','run'):t['year'].pop(field,None)
    t['timing']={m:read(B/(k+'_'+m+'_time.json')) for m in modes}
    t['wind']=read(B/(k+'_wind.json'))
    t['model']={}
    for m in modes:
        item=read(C/k/(m+'.json'))
        for field in ('checkpoint','sha256','input'):item.pop(field,None)
        t['model'][m]=item
    rows,_=check(k)
    t['figure']=[dict(utc=r['utc'],kp=kp(r['t']),wind=r['wind'],delta_s=ticks[r['id']]-r['t']) for r in [rows[i] for i in [0,1,2,8 if k=='polar' else 25]]]
    h=desc[(desc.sat==k)&(desc.group=='main')]
    t['main_average']=h.mean(numeric_only=True).to_dict()
    t['main_bins']=[h.bins.min(),h.bins.max()]
    s=case[(case.sat==k)&(case.group=='main')]
    arrays=check(k)[1]
    peaks=[];high=0;cap=0
    for j,r in enumerate(rows[4:],4):
        truth=arrays['truth'][j]
        v=np.isfinite(truth)&~arrays['known'][j]&b[:,None]
        flux=truth[v]
        high+=int((flux>=5).sum())
        cap+=int((flux>t['training']['maximum']).sum())
        peaks.append(dict(utc=r['utc'],peak=flux.max(),grad=edges(truth,v).mean()))
    truth=pd.DataFrame(peaks).set_index('utc')
    t['hidden']={'above_training_max':cap,'at_least_5':high,'min_peak':truth.peak.min(),'min_grad':truth['grad'].min(),'peak_mean':truth.peak.mean(),'grad_mean':truth['grad'].mean()}
    for name,g in s.groupby('model'):
        t['hidden'][name]={}
        for m in ['peak','grad']:
            x=truth[m];p=g.set_index('utc')[m]*x
            t['hidden'][name][m]=dict(absolute_prediction=p.mean(),ratio_of_means=p.mean()/x.mean(),delta_interval=ci(weights(tuple(x.index))@(p.loc[x.index].values-x.values)))
    t['dates']=[r['utc'] for r in rows[4:]]
    ids=np.load(A/f'cache/train_{y}.npy')
    t['train_matches']=sum(int(r['id'] in ids) for r in rows[4:])
    t['input_product']='Polar UVI LBHL AACGM north v2 80x96' if k=='polar' else 'F16 SSUSI EDR-AURORA north vA8.2.0r000'
write(B/'detail.json',report)
for k in years:
    for field in ('dates','figure','wind'):
        report[k].pop(field)
    for item in report[k]['timing'].values():item.pop('seconds')
report.pop('R3-9',None)
write(U/'summary.json',report)
