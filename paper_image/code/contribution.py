"""Paired change in hidden-cell error. Equal frame weights, day-clustered intervals."""
from art import *
from matplotlib.patches import Patch
import csv,sys
def score(k,nseeds=5):
    rows,u=inputs(k);y=u['truth'];support=np.isfinite(y)&~u['known']&b[None,:,None]
    d=C/k
    all_errors=[]
    for m in modes:
        series=[]
        for seed in range(8711,8711+nseeds):
            stem=m if seed==8711 else f'{m}_{seed}'
            rec=np.load(d/(stem+'.npz'))
            assert json.loads((d/(stem+'.json')).read_text())['seed']==seed
            run=[]
            for tag in ['prior','observed']:
                if tag=='observed':assert np.array_equal(rec[tag][u['known']],y[u['known']])
                err=np.where(support,rec[tag]-y,np.nan)[4:].astype(float)
                run.append([np.nanmean(abs(err),(1,2)),np.sqrt(np.nanmean(err**2,(1,2)))])
            series.append(run)
        all_errors.append(series)
    err=np.array(all_errors).transpose(4,1,3,0,2) # case, seed, metric, model, arm
    assert np.isfinite(err).all()
    days=np.array([j['utc'][:10] for j in rows[4:]])
    groups=np.unique(days)
    mean=err.mean((0,1))
    daily=np.array([err[days==day].mean((0,1)) for day in groups])
    assert np.allclose(daily.mean(0),mean)
    rng=np.random.default_rng(761)
    boot=daily[rng.integers(0,len(groups),(10000,len(groups)))].mean(1)
    change=lambda a:100*(a[...,1]/a[...,0]-1)
    summary=dict(days=len(groups),cases=len(days),seeds=nseeds,axes=['MAE / RMSE','conditional / unconditional','prior / observed'],mean=mean.tolist(),ci=np.percentile(boot,[2.5,97.5],axis=0).tolist(),change_pct=change(mean).tolist(),change_ci=np.percentile(change(boot),[2.5,97.5],axis=0).tolist())
    print(k,summary,flush=True)
    dest=F/'code'/'records';dest.mkdir(exist_ok=True)
    if nseeds==5:
        (dest/(k+'_errors.json')).write_text(json.dumps(summary,indent=2))
        with (dest/(k+'_paired.csv')).open('w') as stream:
            wr=csv.writer(stream);wr.writerow(['utc','cells','gap_centre_mlt','seed','metric','model','no_observations','with_observations'])
            for j,s,t,m in np.ndindex(err.shape[:4]):
                wr.writerow([rows[j+4]['utc'],support[j+4].sum(),rows[j+4]['c'],8711+s,['MAE','RMSE'][t],modes[m],*err[j,s,t,m]])
    return summary
def bars(k,summary):
    f=plt.figure(figsize=(11,5.15))
    palette=['#a3b7c9','#198480']; delta='#aa482d'
    mean=np.array(summary['mean']);low,high=np.array(summary['ci'])
    label(f,.055,.932,names[k],14,True,ha='left')
    handles=[Patch(fc=c,ec='none') for c in palette]
    f.legend(handles,['No observations','With observations'],loc='center right',bbox_to_anchor=(.964,.931),ncol=2,frameon=False,handlelength=1.35,columnspacing=2,fontsize=10.5)
    for t,metric in enumerate(['MAE','RMSE']):
        left=.087+t*.486
        ax=panel(f,left,.135,.392,.61)
        label(f,left-.036,.815,'ab'[t],14,True,ha='left')
        label(f,left,.815,metric,12,True,ha='left')
        ymax=np.max(high[t])*1.24
        ax.set(xlim=(-.84,2.84),ylim=(0,ymax),xticks=[0,2],xticklabels=['Conditional','Unconditional'])
        ax.set_ylabel('Error ('+unit+')',labelpad=6)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#dce4ea',lw=.57)
        ax.tick_params(axis='x',length=0,pad=9,colors=ink)
        ax.tick_params(axis='y',length=3,pad=4,colors=ink)
        ax.spines['bottom'].set_color('#97a6b4');ax.spines['left'].set_visible(False)
        for m in [0,1]:
            xx=2*m+np.array([-.34,.34]);z=mean[t,m]
            ax.bar(xx,z,.52,color=palette,edgecolor='none',zorder=2)
            ax.errorbar(xx,z,yerr=np.maximum(0,[z-low[t,m],high[t,m]-z]),fmt='none',color=ink,capsize=4,capthick=1,lw=1.05,zorder=4)
            pct=summary['change_pct'][t][m]
            dy=max(high[t,m]-z)+.065*ymax
            zz=z+dy
            ax.plot(xx,zz,color=delta,lw=1.5,marker='o',ms=4,mfc='white',mew=1.25)
            ax.text(2*m,max(zz)+.03*ymax,f'{pct:+.1f}%'.replace('-','−'),ha='center',color=delta,fontsize=11,weight='bold')
            for x,y0,y1 in zip(xx,z,low[t,m]):
                ax.text(x,y1-.045*ymax,f'{y0:.3f}',va='top',ha='center',size=9,color='white' if x>2*m else ink,weight='bold')
    save(f,result/'contribution'/k)
if __name__=='__main__':
    for k in names:bars(k,score(k,int(sys.argv[1]) if len(sys.argv)>1 else 5))
