# 轨道配对分析
# 方法　逐轨道比较中心、方向、转折、结构增益与观测贡献，用自助法汇总差异。
# 图件　本程序不单独绘图，关联结果见 figures/supp/（Exp4_Supp_Fig01_Trajectory_Recovery.png, Exp4_Supp_Fig02_Trajectory_Skill.png, Exp4_Supp_Fig03_OVATION_Structural_Gain.png, Exp4_Supp_Fig04_Observation_Contribution.png）。
# 来源　paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/supplementary/code/analyse.py

"""Paired orbit analysis. Run python -B code/analyse.py. Only disposable tables in .tmp."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/supplementary/code/analyse.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

from ablate import *
from functools import lru_cache
from scipy.spatial import cKDTree
from itertools import combinations
import pandas as pd
import warnings
warnings.filterwarnings('ignore',message='Mean of empty slice')
warnings.filterwarnings('ignore',message='All-NaN slice')
pnew=np.load(dest)
plan=json.loads(pnew['meta'].item())
assert a.sha(v.Z)==plan['input_sha'] and a.sha(v.P)==plan['prediction_sha']
def field(i,w,k,r=0):
    if k=='P' or (r and k=='C'):return pnew[key(i,0 if k=='P' else w,r,None)]
    return old(i,w,k)
methods='CUOIRP'
def avg(x):return np.nanmean(x) if len(x) else np.nan
def frac(x,y):return x/y if y>1e-12 else np.nan
def slope(x):
    return np.where(v.triple(x),x[2:]-x[:-2],np.nan)
def direction(x,eps=.25):
    return np.where(np.isfinite(x),np.sign(x)*(np.abs(x)>eps),np.nan)
def turns(x):
    # Two 1h increments sharing the pivot, five complete bins.
    d=direction(slope(x))
    return [(j+2,d[j]) for j in range(len(d)-2) if d[j]*d[j+2]==-1]
def match(t,p):
    truth=turns(t);est=turns(np.where(np.isfinite(t),p,np.nan))
    matches=[]
    for dt in [0,1]:
        for j,sign in truth:
            if any(x[0]==j for x in matches):continue
            for k,s in est:
                if sign==s and abs(j-k)==dt and not any(x[1]==k for x in matches) and np.isfinite(t[min(j,k)-2:max(j,k)+3]).all():
                    matches.append((j,k));break
    return [len(truth),len(est),len(matches),len(est)-len(matches),sum(abs(j-k)*.5 for j,k in matches)]
def angles(k,q,c,n):
    def xyz(mask):
        i,j=np.where(mask);x,y=np.deg2rad(v.lat[i]),np.deg2rad(v.mlt[j]*15)
        return np.c_[np.cos(x)*np.cos(y),np.cos(x)*np.sin(y),np.sin(x)]
    a=np.full(q.shape,np.nan)
    a[q]=np.rad2deg(2*np.arcsin(cKDTree(xyz(k)).query(xyz(q))[0]/2))
    return np.nanmean(a[v.B][:,v.order(c,n)].reshape(40,-1,2),axis=(0,2))
def centres(i,w,zone,r=0):
    q,c,n=regions(i,w,zone)
    lines={};visible={};images={}
    for k in 'Y'+methods:
        x=field(i,w,k,r);images[k]=x
        line,f,valid=v.bins(x,q,c,n)
        lines[k]=line
        visible[k]=np.where(valid&(f.max(0)>=.2),line,np.nan)
    return q,c,n,lines,visible,images
def scores(lines,keys,eps=.25):
    t=lines['Y']
    tt=slope(t);td=direction(tt,eps)
    good=np.isfinite(t)&np.logical_and.reduce([np.isfinite(lines[k]) for k in keys])
    win=v.triple(np.where(good,t,np.nan))
    varying=np.isfinite(td)&(td!=0)
    alltr=np.isfinite(td)
    nonflat=win&varying
    seg=[s for s in runs(good) if len(s)>=2]
    def shape(x):
        return avg([val for s in seg for val in abs(x[s]-x[s].mean())])
    result={}
    for k in keys:
        p=lines[k];pp=slope(p);pd=direction(pp,eps)
        same=(td==pd)
        actual=np.isfinite(tt)&np.isfinite(pp)
        err=p-t
        z=dict(center=avg(abs(err[good])),bias=avg(err[good]),trend=avg(abs(pp[win]-tt[win])),
          flat=avg(abs(tt[win])),amp=avg(abs(pp[win])),shape=shape(err),shapeF=shape(t),
          acc=avg(same[nonflat]),pole=avg(same[win&(td==1)]),equator=avg(same[win&(td==-1)]),
          flatpred=avg(pd[nonflat]==0),opposite=avg(pd[nonflat]==-td[nonflat]),
          success=avg(same[varying]),falseTurn=avg(pd[win&(td==0)]!=0),
          miss=avg(~np.isfinite(p[np.isfinite(t)])),misswin=avg(~np.isfinite(pp[alltr])),
          missdir=avg(~np.isfinite(pp[varying])),centerN=good.sum(),winN=win.sum(),dirN=nonflat.sum(),
          trueN=np.isfinite(t).sum(),trueW=alltr.sum(),trueD=varying.sum(),flatN=(win&(td==0)).sum(),
          poleN=(win&(td==1)).sum(),eqN=(win&(td==-1)).sum(),
          mx=avg(tt[win]),my=avg(pp[win]),xx=avg(tt[win]**2),yy=avg(pp[win]**2),xy=avg(tt[win]*pp[win]))
        result[k]=z
    return result
def pixels(q,images,keys):
    t=images['Y'][q].astype(float)
    area=np.broadcast_to(np.cos(np.deg2rad(v.lat[:,None])),q.shape)[q]
    out={}
    for k in keys:
        p=images[k][q].astype(float)
        z=dict(rmse=np.sqrt(np.mean((t-p)**2)))
        for x,s in [(.2,''),(.5,'5'),(1.,'10')]:
            a=t>=x;b=p>=x
            tp=(a&b).sum()
            for name,value in dict(iou=frac(tp,(a|b).sum()),prec=frac(tp,b.sum()),rec=frac(tp,a.sum()),
                    fa=area[b&~a].sum()/area.sum(),empty=int(not (a|b).any())).items():z[name+s]=value
        out[k]=z
    return out
def corr(u):
    with np.errstate(invalid='ignore',divide='ignore'):
        return (u[...,4]-u[...,0]*u[...,1])/np.sqrt((u[...,2]-u[...,0]**2)*(u[...,3]-u[...,1]**2))
def mover(lines):
    t,o,c,r=[lines[k] for k in 'YOCR']
    good=np.isfinite(t+o+c+r)
    out={}
    for k,x in [('C',c),('R',r)]:
        b=o-t;step=x-o;g=abs(b)-abs(x-t)
        z={}
        for cat,mask in [('any',good),('hi',good&(b>.25)),('lo',good&(b<-.25)),('near',good&(abs(b)<=.25))]:
            z[cat]=[mask.sum(),(g[mask]>0).sum(),g[mask].sum(),(step[mask]*b[mask]<0).sum(),
                ((step[mask]*b[mask]<0)&(g[mask]<0)).sum(),step[mask].sum(),((x[mask]-t[mask])*b[mask]<0).sum()]
        out[k]=z
    return out
def state(t,x):
    return np.select([~np.isfinite(x),x==t,x==0],['miss','hit','flat'],'opposite')
def transitions(lines):
    td=direction(slope(lines['Y']));valid=np.isfinite(td)&(td!=0)
    out={}
    for k in 'OCRP':out[k]=state(td,direction(slope(lines[k])))[valid]
    return out
@lru_cache(None)
def bootstrap(n,m):
    rng=np.random.default_rng(2026)
    groups=[i for i in (n,m) if i]
    return np.hstack([rng.multinomial(i,np.full(i,1/i),size=5000)/i for i in groups])/len(groups)
def describe(ix,X,op=None):
    yr=np.array([cases[i]['year'] for i in ix])
    n=len(ix);a=(yr==2005).sum();b=n-a
    assert np.all(np.diff(yr)>=0)
    if not n:return {}
    w=bootstrap(a,b)
    def f(x):return op(x) if op else x[...,0]
    A=X[:a].mean(0) if a else np.full(X.shape[1],np.nan)
    B=X[a:].mean(0) if b else np.full(X.shape[1],np.nan)
    est=np.nanmean([A,B],axis=0)
    r=f(est);sim=f(w@X)
    l,h,sl,sh=np.nanquantile(sim,[.025,.975,.025/27,1-.025/27]) if n>=5 and min(x for x in [a,b] if x)>1 else [np.nan]*4
    delete=[]
    for j in range(n):
        count,group=(a,A) if j<a else (b,B)
        if count>1:delete.append(f(est+(group-X[j])/(count-1)/(2 if a*b else 1)))
    return dict(n=n,n05=a,n06=b,m=r,y05=f(A),y06=f(B),raw=f(X.mean(0)),lo=l,hi=h,simlo=sl,simhi=sh,
            minimum=min(delete,default=np.nan),maximum=max(delete,default=np.nan))
def div(arr):
    with np.errstate(invalid='ignore',divide='ignore'):
        return np.where(arr[...,1]>1e-12,arr[...,0]/arr[...,1],np.nan)
def reduced(df,metric):
    if metric in ('skill','ratio','shapeSkill','corr'):
        cols={'skill':['trend','flat'],'ratio':['amp','flat'],'shapeSkill':['shape','shapeF'],'corr':['mx','my','xx','yy','xy']}[metric]
        fn={'skill':lambda z:1-div(z),'shapeSkill':lambda z:1-div(z),'ratio':div,'corr':corr}[metric]
    else:cols,fn=[metric],None
    sub=df[cols].dropna()
    return describe(sub.index,sub.values,fn)
def countcol(metric):
    if metric in ('acc','flatpred','opposite'):return 'dirN'
    if metric in ('trend','flat','amp','ratio','skill','corr'):return 'winN'
    if metric=='pole':return 'poleN'
    if metric=='equator':return 'eqN'
    if metric in ('success','missdir'):return 'trueD'
    if metric=='falseTurn':return 'flatN'
    if metric=='misswin':return 'trueW'
    if metric in ('center','bias','shape','shapeF','shapeSkill'):return 'centerN'
    return 'trueN'
def balanced(df):
    # Equal weight per available year within each direction, equal directions.
    sub=df[['pole','equator']].dropna(how='all')
    if sub.empty or sub.isna().all().any():return {}
    years=np.array([cases[i]['year'] for i in sub.index])
    a=(years==2005).sum();n=len(sub)
    x=sub.values
    def op(u):
        # conditional class recalls, exclude absent classes rather than scoring as 0
        with np.errstate(invalid='ignore',divide='ignore'):
            return np.mean(np.nanmean(np.stack([u[...,j:j+2]/u[...,j+2:j+4] for j in [0,4]]),axis=0),axis=-1)
    mat=np.c_[np.nan_to_num(x),np.isfinite(x)]
    mat=np.c_[mat*(years==2005)[:,None],mat*(years==2006)[:,None]]
    sim=op(bootstrap(a,n-a)@mat)
    lo,hi=np.nanquantile(sim,[.025,.975]) if (np.isfinite(sim).mean()>.95 and n>=5) else (np.nan,np.nan)
    return dict(n=n,m=op(mat.mean(0)),lo=lo,hi=hi)
def diff(df,key,sign=1):
    q=df.dropna()
    if not len(q):return {}
    x=sign*(q.iloc[:,0]-q.iloc[:,1])
    r=describe(q.index,x.values[:,None])
    r.update(win=int((x>1e-10).sum()),loss=int((x< -1e-10).sum()),tie=int((abs(x)<=1e-10).sum()))
    for k in q.columns:r[k]=reduced(q,k)['m']
    return r
positive={'acc','pole','equator','success'}
def sign(metric):return 1 if metric in positive or metric.startswith(('iou','rec','prec')) else -1
def ew(frame):
    return frame.groupby([cases[i]['year'] for i in frame.index]).mean().mean()
def compute():
    tmp.mkdir(exist_ok=True)
    rows=[];mov=[];trans=[];dist=[];rep=[];seg=[];turn=[];contr=[];amp=[]
    for i in ids:
        for w in W:
            for zone in ['core','all']:
                q,c,n,x,x2,im=centres(i,w,zone)
                pixels0=pixels(q,im,methods)
                D=angles(masks(i,w)[0],q,c,n)
                info=dict(i=i,w=w,z=zone)
                for mode,t in [('pos',x),('vis',x2)]:
                    rr=runs(np.isfinite(t['Y']))
                    seg.append(dict(**info,mode=mode,num=sum(map(len,rr)),runs=len(rr),longest=max(map(len,rr),default=0),windows=len(slope(t['Y'])[v.triple(t['Y'])])))
                    for keys in list(methods)+(['CUOIR','CO','CR','CI','CU','CP','PCOR'] if mode=='pos' else ['CO','CR','CP','PCOR']):
                        for k,z in scores(t,keys).items():
                            if mode=='pos' and zone=='core':z.update(pixels0[k])
                            rows.append(dict(**info,mode=mode,keys=keys,method=k,**z))
                    for k in methods:
                        turn.append([i,w,zone,mode,k,*match(t['Y'],t[k])])
                for eps in [.1,.5]:
                    for k in methods:
                        rows.append(dict(**info,mode=str(eps),keys=k,method=k,**scores(x,k,eps)[k]))
                for k,stats in mover(x).items():
                    for typ,values in stats.items():mov.append([i,w,zone,k,typ,*values])
                for j,states in enumerate(zip(*transitions(x).values())):trans.append([i,w,zone,j,*states])
                # Distances per reference bin, and mean of all 3 bins for a 1 h slope
                for what in ['center','trend']:
                    vectors={k:(l if what=='center' else slope(l)) for k,l in x.items() if k in 'YPCOR'}
                    ds=D if what=='center' else (D[2:]+D[1:-1]+D[:-2])/3
                    y=vectors.pop('Y');ok=np.isfinite(y)&np.logical_and.reduce([np.isfinite(z) for z in vectors.values()])
                    for j in np.where(ok)[0]:
                        errors=[abs(vectors[k][j]-y[j]) for k in 'PCOR']
                        dist.append([i,w,zone,what,j,ds[j],*errors])
                valid=np.isfinite(x['Y']+x['P']+x['C'])
                cp=(im['C'][q].astype(float)-im['P'][q])
                contr.append([i,w,zone,np.sqrt(np.mean(cp**2)),avg(abs((x['P']-x['C'])[valid])),avg(abs(slope(x['P'])-slope(x['C']))),np.sqrt(np.mean(data['Y'][i][q]**2))])
                for k in methods:
                    p=slope(x[k]);y=slope(x['Y']);ok=np.isfinite(y+p)
                    for aa,bb in zip(y[ok],p[ok]):amp.append([i,w,zone,k,aa,bb])
                if zone=='core' and w in [8,12] and i in plan['selected']:
                    for r in range(3):
                        q,_,_,rr,_,m=centres(i,w,zone,r)
                        t=scores(rr,'CP');pix=pixels(q,m,'CP')
                        for k in 'CP':rep.append(dict(i=i,w=w,r=r,method=k,**t[k],**pix[k]))
    F=pd.DataFrame(rows)
    results=[]
    def append(info,metric,ans,source):
        if not ans:return
        col=countcol(metric)
        results.append(dict(**info,metric=metric,**ans,units=source[col].sum() if col in source else 0))
    metrics='center bias trend flat shape shapeF acc pole equator flatpred opposite success falseTurn miss misswin missdir skill ratio shapeSkill corr'.split()
    area='rmse iou prec rec fa iou5 prec5 rec5 fa5 iou10 prec10 rec10 fa10'.split()
    for (zone,mode,keys,k,w),sub in F.groupby(['z','mode','keys','method','w']):
        info=dict(z=zone,mode=mode,keys=keys,k=k,w=w)
        f=sub.set_index('i').sort_index()
        if mode=='pos' and (len(keys)==1 or keys in ['CUOIR','PCOR']):ms=metrics
        elif mode=='vis' and len(keys)==1:ms=['center','trend','miss','misswin','acc','skill','success','flat']
        elif mode in ('0.1','0.5'):ms=['acc','pole','equator','success','flatpred','opposite']
        else:ms=['center','bias','trend','acc','flat','skill','ratio','shape']
        if zone=='core' and len(keys)==1 and mode=='pos':ms=ms+area
        for metric in ms:append(info,metric,reduced(f,metric),f)
        if 'acc' in ms:append(info,'balanced',balanced(f),f)
        if mode=='pos' and len(keys)==1:
            for metric,base in [('trend','flat'),('shape','shapeF')]:
                r=diff(f[[metric,base]],metric,-1)
                append(info,'vs'+base,r,f)
    print('absolute',len(results),flush=True)
    for (zone,mode,keys,w),sub in F[F['keys'].str.len().isin([2,4])].groupby(['z','mode','keys','w']):
        tables={k:u.set_index('i').sort_index() for k,u in sub.groupby('method')}
        mult=keys=='PCOR'
        info=dict(z=zone,mode=mode,keys=keys,k='gain',w=w)
        for metric in ['center','trend','shape','acc','pole','equator']+(area if zone=='core' and mode=='pos' else []):
            q=pd.DataFrame({k:tables[k][metric] for k in keys}).dropna()
            if not len(q):continue
            s=sign(metric)
            if mult:
                q['gD']=s*(q.C-q.P);q['gR']=s*(q.R-q.O)
                r=diff(q[['gD','gR',*keys]],metric)
            else:r=diff(q,metric,s)
            append(info,metric,r,tables['C'].loc[q.index])
    # Event set intersection across all widths, same windows within each contrast.
    for (zone,keys),sub in F[(F['mode']=='pos')&F['keys'].isin(['C','CO','CR','CP','PCOR','CI','CUOIR'])].groupby(['z','keys']):
        for metric in ['center','trend','acc','shape']:
            if keys=='C' and metric!='trend':continue
            tab=sub.pivot(index='i',columns=['w','method'],values=metric).dropna()
            for w in W:
                q=tab[w].copy();s=sign(metric)
                if not len(q):continue
                if keys=='C':q['F']=sub[sub.w==w].set_index('i').loc[q.index,'flat']
                if keys=='PCOR':
                    q['gD']=s*(q.C-q.P);q['gR']=s*(q.R-q.O)
                    result=diff(q[['gD','gR']],metric)
                elif keys=='CUOIR':result=diff(q[['C','I']],metric,s)
                else:result=diff(q[['C','F' if keys=='C' else keys[1]]],metric,s)
                results.append(dict(z=zone,mode='common',keys=keys,k='gain',metric=metric,w=w,**result))
    dt=pd.DataFrame(dist,columns='i w z what j deg P C O R'.split())
    dt['bin']=np.digitize(dt.deg,[5,10,15,20])
    for (zone,metric,band),g in dt.groupby(['z','what','bin']):
        q=g.groupby('i')[list('PCOR')].mean()
        q['gD']=q.P-q.C;q['gR']=q.O-q.R
        for key,lst,s in [('PCOR',['gD','gR','P','C','O','R'],1),('CP',['C','P'],-1),('RO',['R','O'],-1)]:
            results.append(dict(z=zone,mode='distance',keys=key,k='gain',metric=metric,w=band,
              units=len(g),deg=g.deg.mean(),**diff(q[lst],metric,s)))
    tables=dict(res=pd.DataFrame(results),events=F,segments=pd.DataFrame(seg),extra=pd.DataFrame(rep),
          correction=pd.DataFrame(mov,columns='i w z k cat n improved gain right over shift cross'.split()),
          transitions=pd.DataFrame(trans,columns='i w z j O C R P'.split()),
          change=pd.DataFrame(contr,columns='i w z flux center trend rms'.split()),
          amplitudes=pd.DataFrame(amp,columns='i w z k ref pred'.split()),
          turns=pd.DataFrame(turn,columns='i w z mode k truth predicted matches false shift'.split()))
    for name,x in tables.items():x.to_pickle(tmp/(name+'.pkl'))
    print('summary rows',len(results))
def table(k):return pd.read_pickle(tmp/(k+'.pkl'))
if __name__=='__main__':compute()
