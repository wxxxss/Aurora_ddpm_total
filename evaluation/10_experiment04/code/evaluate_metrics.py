# 实验 4 重建误差与形态
# 方法　重读预测，在同一有效支持上计算多尺度误差、中心位置、边缘与能量指标，汇总配对统计。
# 图件　本程序不单独绘图，关联结果见 figures/exp_skill/（Exp4_Fig02_Multiscale_Reconstruction_Skill.png, Exp4_Fig03_Auroral_Morphology_and_Trajectory.png, Exp4_Fig04_Structural_and_Energetic_Evaluation.png）。
# 来源　paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/code/evaluate_metrics.py

"""Re-evaluate lossless predictions from experiment root. No torch or NPU required."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/code/evaluate_metrics.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

from run_experiment import *
import pandas as pd
from functools import lru_cache
nan=np.nan
def mean(x):
    v=np.asarray(x,float)
    return v[np.isfinite(v)].mean() if np.isfinite(v).any() else nan
def ratio(x,y):return x/y if y>0 else nan
def mae(x):return mean(abs(x))
def bins(x,q,c,w):
    ix=order(c,w)
    a=x[B][:,ix].reshape(40,-1,2).astype(float)
    full=q[B][:,ix].reshape(40,-1,2).all((0,2))
    profile=a.mean(axis=2)
    profile[:,~full]=nan
    mass=profile*np.cos(np.deg2rad(lat[B,None]))
    total=mass.sum(0)
    center=np.divide((mass*lat[B,None]).sum(0),total,out=np.full_like(total,nan),where=total>0)
    return center,profile,full
def edges(f):
    active=f>=.2
    n=active.shape[1]
    low,high=np.full((2,n),nan)
    reasons=np.full(n,'missing',dtype='U12')
    for j in range(n):
        v=f[:,j]
        if not np.isfinite(v).all():continue
        idx=np.flatnonzero(active[:,j])
        if not len(idx):reasons[j]='empty'
        elif idx[0]==0 or idx[-1]==39:reasons[j]='truncated'
        elif np.any(np.diff(idx)>1):reasons[j]='multiple'
        else:
            l,h=idx[[0,-1]]
            low[j]=lat[B][l]-(lat[1]-lat[0])/2
            high[j]=lat[B][h]+(lat[1]-lat[0])/2
            reasons[j]='ok'
    return np.array([low,high,high-low]),reasons
def triple(c):return np.isfinite(c[:-2]+c[1:-1]+c[2:])
def structural(z,t,p,ok,te,pe,edgeok,prefix=''):
    err=np.where(ok,p-t,nan)
    n=int(ok.sum())
    trends=triple(err)
    e=np.where(edgeok[None,:],pe-te,nan)
    # Remove a constant offset separately within each contiguous run.
    adjacent=np.zeros_like(ok)
    adjacent[1:]|=ok[1:]&ok[:-1]
    adjacent[:-1]|=ok[1:]&ok[:-1]
    shape=err.copy()
    shape[~adjacent]=nan
    for run in np.split(np.flatnonzero(adjacent),np.where(np.diff(np.flatnonzero(adjacent))>1)[0]+1):
        if len(run):shape[run]-=shape[run].mean()
    values=dict(center_n=n,center_mae=mae(err),center_bias=mean(err),shape_mae=mae(shape),
      trend_n=trends.sum(),trend_mae=mae((err[2:]-err[:-2])[trends]),
      boundary_n=edgeok.sum(),eq_mae=mae(e[0]),pole_mae=mae(e[1]),width_mae=mae(e[2]),width_bias=mean(e[2]))
    z.update({prefix+k:v for k,v in values.items()})
def measures(y,pred,q,c,w):
    t=y[q].astype(float)
    area=np.broadcast_to(np.cos(np.deg2rad(lat[:,None])),q.shape)[q]
    refP=t@area
    tc,tf,full=bins(y,q,c,w)
    te,tr=edges(tf)
    lines={k:bins(p,q,c,w)[:2] for k,p in pred.items()}
    bounds={k:edges(v[1]) for k,v in lines.items()}
    common=np.isfinite(tc)&np.logical_and.reduce([np.isfinite(v[0]) for v in lines.values()])
    edge_common=(tr=='ok')&np.logical_and.reduce([x[1]=='ok' for x in bounds.values()])
    for k,arr in pred.items():
        p=arr[q].astype(float)
        e=p-t
        rmse=np.sqrt(np.mean(e**2))
        P=p@area
        z=dict(method=k,pixels=t.size,rmse=rmse,mae=mae(e),bias=e.mean(),rrmse=ratio(rmse,np.sqrt(np.mean(t*t))),
          peak_abs=abs(p.max()-t.max()),peak_ratio=ratio(p.max(),t.max()),peak=p.max(),ref_peak=t.max(),
          energy=P,ref_energy=refP,energy_abs=abs(P-refP),energy_bias=P-refP,
          energy_rel=ratio(abs(P-refP),refP),energy_ratio=ratio(P,refP),area_flux_abs=abs(P-refP)/area.sum(),
          ref_rms=np.sqrt(np.mean(t*t)),ref_mean=t.mean(),pred_mean=p.mean())
        for threshold,s in [(.2,''),(.5,'05'),(1.,'10')]:
            a0=t>=threshold; a1=p>=threshold
            tp=(a0&a1).sum();fn=(a0&~a1).sum();fp=(~a0&a1).sum()
            for name,value in dict(iou=ratio(tp,tp+fn+fp),precision=ratio(tp,tp+fp),
              recall=ratio(tp,tp+fn),miss=ratio(fn,tp+fn),false_area=area[~a0&a1].sum()/area.sum(),
              both_empty=int(tp+fn+fp==0),no_detection=int(a0.any() and not a1.any())).items():z[name+s]=value
        pc,pf=lines[k]
        pe,pr=bounds[k]
        ref=np.isfinite(tc)
        vp=np.isfinite(pc)
        z.update(full_bins=full.sum(),ref_centers=ref.sum(),ref_trends=triple(tc).sum(),
           center_missed=(ref&~vp).sum(),center_miss=ratio((ref&~vp).sum(),ref.sum()),
           ref_center=mean(tc),pred_center=mean(pc[ref]),ref_width=mean(te[2]),pred_width=mean(pe[2,tr=='ok']))
        for name,r in [('ref',tr),('pred',pr)]:
            for reason in ['ok','missing','empty','truncated','multiple']:z[name+'_'+reason]=(r==reason).sum()
        structural(z,tc,pc,ref&vp,te,pe,(tr=='ok')&(pr=='ok'))
        structural(z,tc,pc,common,te,pe,edge_common,'common_')
        yield z
def metrics(m,data):
    results=[]
    assert a.sha(P)==m['prediction_sha'] and a.sha(Z)==m['input_sha']
    with np.load(P) as f:
        for j,job in enumerate(m['jobs']):
            i,w,g=job
            c=m['cases'][i]
            h=c['widths'][W.index(w)]
            y,k,O=fields(data,job)
            p={key:f[f'{j}_{key}'] for key in ('CIR' if g=='band' else 'CUIR' if g=='A3' else 'CUI')}
            if g=='A3':p['O']=np.where(k,y,O)
            for arr in p.values():verify(y,k,arr)
            mode='band' if g=='band' else 'full'
            zones={'core1':1}
            if w>=2:zones['core2']=2
            if w>=4 and c['cores'][2]==1:zones['core4']=4
            if h['coverage']>=.5 and h['n']>=20:zones['all']=w
            for zone,r in zones.items():
                q=data['Q'][i,W.index(r)]
                assert not (q&k).any()
                row=dict(event=i,case=c['case'],year=c['year'],tier=c['tier'],center=c['center'],width=w,group=g,
                    zone=zone,support=h['support'],coverage=h['coverage'],distance=h[mode]['deg1'][0],
                    grid_distance=h[mode]['index1'][0],all_widths=int(all(t['all_ok'] for t in c['widths'])))
                for z in measures(y,p,q,c['center'],r):
                    results.append({**row,**z})
    df=pd.DataFrame(results)
    assert df.rmse.notna().all() and not df.duplicated(['event','width','group','zone','method']).any()
    df.to_csv(R/'metrics.csv',index=False)
    return df

@lru_cache(None)
def weights(n1,n2):
    rng=np.random.default_rng(2026)
    years=[n for n in (n1,n2) if n]
    boot=np.hstack([rng.multinomial(n,np.ones(n)/n,size=5000)/n for n in years])/len(years)
    wt=np.hstack([np.full(n,1/n) for n in years])/len(years)
    return wt,boot
def summary(values,years,ids,base=None,direction=1):
    good=np.isfinite(values)
    if base is not None:good&=np.isfinite(base)
    n=int(good.sum())
    if not n:return dict(n=0)
    yr=years[good]; idx=ids[good]
    n1=int((yr==2005).sum())
    wt,boot=weights(n1,n-n1)
    x=values[good]
    if base is not None:
        ref=base[good]
        x=x-ref
    est=wt@x
    lo,hi=np.quantile(boot@x,[.025,.975]) if n>=5 and min([j for j in (n1,n-n1) if j])>=2 else (nan,nan)
    # Median of individual events, weighted for equal year contributions.
    order0=np.argsort(x)
    cw=np.cumsum(wt[order0])
    median=np.mean(x[order0[np.searchsorted(cw,[.5-1e-10,.5+1e-10])]])
    out=dict(n=n,n05=n1,n06=n-n1,mean=est,median=median,lo=lo,hi=hi)
    if base is not None:
        if direction:
            out.update(wins=int((direction*x<0).sum()),ties=int((x==0).sum()),
              win_rate=wt@(direction*x<0),improvement=ratio(-direction*est,wt@ref))
        loo=[]
        for i in range(n):
            same=yr==yr[i]
            if same.sum()>1:
                loo.append((est+wt[i]*(x[same].mean()-x[i])*same.sum()/(same.sum()-1),idx[i]))
        if loo:out.update(loo_min=min(loo)[0],loo_max=max(loo)[0],drop_min=min(loo)[1],drop_max=max(loo)[1])
    return out
keys='rmse mae bias rrmse peak_abs peak_ratio energy_abs energy_bias energy_rel energy_ratio area_flux_abs iou precision recall miss false_area both_empty iou05 iou10 precision05 precision10 recall05 recall10 miss05 miss10 false_area05 false_area10 both_empty05 both_empty10 center_mae center_bias shape_mae trend_mae center_miss eq_mae pole_mae width_mae width_bias common_center_mae common_center_bias common_shape_mae common_trend_mae common_eq_mae common_pole_mae common_width_mae'.split()
core='rmse mae rrmse peak_abs energy_rel area_flux_abs iou iou05 iou10 miss center_mae trend_mae shape_mae center_miss common_center_mae common_shape_mae common_trend_mae common_width_mae'.split()
def statistics(df):
    rows=[]
    def add(g,z,w,sample,year,method,a0,ref=None,metric_keys=core):
        for key in metric_keys:
            sign=-1 if key.startswith(('iou','precision','recall')) else 1
            result=summary(a0[key].values,a0.year.values,a0.index.values,None if ref is None else ref[key].values,sign)
            rows.append(dict(group=g,zone=z,width=w,sample=sample,year=year,method=method,metric=key,**result))
    for (g,z,w),block in df.groupby(['group','zone','width']):
        parts={'eligible':block}
        if z=='all':parts['common']=block[block.all_widths==1]
        if g=='A3':
            parts.update({key:part for key,part in block.groupby('support')})
        for label,sub in parts.items():
            if not len(sub):continue
            for year,ss in [('both',sub)]+[(str(y),v) for y,v in sub.groupby('year')]:
                tabs={k:f.set_index('event').sort_index() for k,f in ss.groupby('method')}
                detail=label in ('eligible','common')
                for k,f in tabs.items():
                    add(g,z,w,label,year,k,f,metric_keys=keys if detail else ['rmse','mae','rrmse','iou','center_mae','trend_mae'])
                    if k!='C':
                        add(g,z,w,label,year,'C-'+k,tabs['C'],f,core if detail else ['rmse','iou','center_mae','trend_mae'])
                if detail:
                    for k in ['O','R','U']:
                        if k in tabs:add(g,z,w,label,year,k+'-I',tabs[k],tabs['I'],['rmse','rrmse','mae','iou','center_mae','trend_mae'])
    for (z,w,k),sub in df.groupby(['zone','width','method']):
        for g1,g2 in [('A2','A1'),('A3','A2'),('band','A3')]:
            aa,bb=[sub[sub.group==g].set_index('event').sort_index() for g in [g1,g2]]
            ix=aa.index.intersection(bb.index)
            if len(ix):
                for y in ['both','2005','2006']:
                    idx=ix if y=='both' else ix[aa.loc[ix,'year'].values==int(y)]
                    add(g1+'-'+g2,z,w,'eligible',y,k,aa.loc[idx],bb.loc[idx],['rmse','mae','rrmse','center_mae','iou','trend_mae'])
    stats=pd.DataFrame(rows)
    stats.to_csv(R/'statistics.csv',index=False,float_format='%.10g')
    print('rows',len(df),len(stats))
    return stats
if __name__=='__main__':
    m=read(H)
    df=metrics(m,dict(np.load(Z)))
    stats=statistics(df)
    print(stats.query("group=='A3' and zone=='core1' and sample=='eligible' and year=='both' and metric=='rmse' and method=='C-I'").to_string(index=False))
