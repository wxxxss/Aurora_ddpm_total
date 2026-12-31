# 实验 4 正文四图
# 方法　读取冻结的掩膜、预测及统计表，绘制覆盖、尺度技巧、形态轨迹、结构与能量四组面板。
# 图件　归档图见 figures/exp_geometry/（Exp4_Fig01_Matched_Masks_and_Coverage.png）、figures/exp_skill/（Exp4_Fig02_Multiscale_Reconstruction_Skill.png, Exp4_Fig03_Auroral_Morphology_and_Trajectory.png, Exp4_Fig04_Structural_and_Energetic_Evaluation.png）。
# 来源　paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/code/plot_figures.py

"""Render publication PNGs. Run after evaluate_metrics.py. Geometry and case can be rendered separately."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/code/plot_figures.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

from evaluate_metrics import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap,PowerNorm
from matplotlib.ticker import MaxNLocator,FuncFormatter
from PIL import Image
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans','DejaVu Sans'],'font.size':8,
 'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
 'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#626970',
 'text.color':'#18212b','axes.labelcolor':'#18212b','xtick.color':'#313943','ytick.color':'#313943',
 'xtick.major.size':2.5,'ytick.major.size':2.5,'lines.linewidth':1.15,'legend.frameon':False,
 'savefig.facecolor':'white','axes.unicode_minus':True})
files=['Matched_Masks_and_Coverage','Multiscale_Reconstruction_Skill','Auroral_Morphology_and_Trajectory','Structural_and_Energetic_Evaluation']
methods='CUOIR'
color=dict(zip('Y'+methods,['#202020','#0072B2','#56B4E9','#7A7A7A','#D55E00','#009E73']))
label=dict(zip('Y'+methods,['SSUSI','Conditional','Unconditional','OVATION','Spatial','Residual']))
marker=dict(zip('Y'+methods,['o','o','s','^','D','v']))
ls=dict(zip('Y'+methods,['-','-','--','-.','-','--']))
def style(k):
    return dict(color=color[k],marker=marker[k],linestyle=ls[k],markersize=3.2,markeredgewidth=.4,markeredgecolor='white',label=label[k])
def legend(f,keys,y):
    f.legend(handles=[Line2D([],[],**style(k)) for k in keys],loc='center',bbox_to_anchor=(.5,y),ncol=len(keys),columnspacing=1.3,handletextpad=.5,handlelength=2.5)
def panel(ax,i,s,polar=False):
    x=-.15 if polar else -.19
    y=1.17 if polar else 1.10
    ax.text(x,y,chr(97+i),weight='bold',size=11,transform=ax.transAxes,va='center')
    ax.text(.52 if polar else -.03,y,s,weight='bold',size=8.3,ha='center' if polar else 'left',va='center',transform=ax.transAxes)
    if not polar:
        ax.set_axisbelow(True); ax.grid(axis='y',color='#dfe3e6',lw=.45)
        ax.yaxis.set_major_locator(MaxNLocator(5))
def export(f,n):
    path=E/'figures'/('Exp4_Fig%02d_'%n+files[n-1]+'.png')
    f.savefig(path,dpi=450,metadata={'Software':'Matplotlib'})
    plt.close(f)
    with Image.open(path) as im:
        im.load()
        print(path.name,im.size,path.stat().st_size,a.sha(path))
def polar(f,rect,i,title,x,norm,outline=False,design=0):
    ax=f.add_axes(rect,projection='polar')
    ax.set_theta_zero_location('S');ax.set_theta_direction(1)
    th=(np.arange(97)-.5)*2*np.pi/96
    rad=np.clip(np.linspace(-.5,79.5,81)*40/79,0,40)
    ax.grid(False)
    ax.set_facecolor('#e5e8eb')
    if design:
        field=np.where(S,0.,nan)
        field[S&gap(c,design)]=1
        field[S&gap(c,1,True)]=2
        im=ax.pcolormesh(th,rad,field[::-1],cmap=ListedColormap(['#397895','#f1cf97','#932d53']),vmin=0,vmax=2,shading='flat')
    else:
        im=ax.pcolormesh(th,rad,x[::-1],norm=norm,cmap='viridis',shading='flat')
    if outline and i==1:
        hidden=np.where(S&~K,1.,nan)
        ax.pcolormesh(th,rad,hidden[::-1],cmap=ListedColormap(['#f1cf97']),vmin=0,vmax=1,shading='flat')
    ax.set_ylim(0,40)
    ax.set_xticks(np.arange(4)*np.pi/2,labels=['00','06','12','18'])
    ax.tick_params(axis='x',pad=-1,labelsize=7)
    ax.set_yticks([10,20,30]);ax.set_yticklabels([])
    ax.grid(color='#949da6',lw=.45,alpha=.65)
    for radius in [10,20,30]:
        ax.text(2.39,radius,str(90-radius)+'°',fontsize=5.8,ha='center',va='center',
            bbox=dict(facecolor='white',edgecolor='none',alpha=.76,pad=.25))
    ax.spines['polar'].set_linewidth(.55)
    if outline or design:
        for side in [-1,1]:
            t=(c+side*(design or w)/2-.125)*np.pi/12
            ax.plot([t,t],[0,40],lw=1.05,color='white')
            ax.plot([t,t],[0,40],lw=.8,color='#1d2227',ls=(0,(3,2)))
    panel(ax,i,title,True)
    return im
def bar(f,im,rect):
    cb=f.colorbar(im,cax=f.add_axes(rect),orientation='horizontal')
    cb.set_ticks(np.linspace(0,im.norm.vmax,6))
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.1f}'))
    cb.set_label('Electron energy flux (erg cm$^{-2}$ s$^{-1}$)   ·   square-root colour scale',labelpad=1.5)
    cb.outline.set_visible(False)
def axisw(ax,ws=W):
    ax.set_xticks(ws);ax.set_xlim(min(ws)-.55,12.6)
    ax.set_xlabel('Gap width (h MLT)',labelpad=1)
def geometry_table():
    for width in W:
        rr=[v for case in m['cases'] for v in case.get('widths',[]) if v['width']==width]
        stat=lambda x:np.array(x).mean(axis=0).round(3).tolist()
        print(width,stat([[v['coverage'],v['n'],v['full_bins'],v['triples'],v['full']['n'],v['full']['band_n'],v['left'],v['right']] for v in rr]),
          [sum(v['support']==s for v in rr) for s in ('bilateral','unilateral','sparse')],
          [[stat([v[q][k] for v in rr]) for k in ('index1','deg1')] for q in ('full','band')])
def fig1():
    f=plt.figure(figsize=(7.22,7.03))
    norm=PowerNorm(.5,vmin=0,vmax=np.ceil(max(np.nanmax(Y),O.max())*10)/10)
    for j,(title,x) in enumerate(zip(['Complete OVATION','Original SSUSI','Swath-masked OVATION'],[O,Y,np.where(S,O,nan)])):
        im=polar(f,[.058+j*.331,.712,.222,.228],j,title,x,norm)
    bar(f,im,[.215,.655,.57,.015])
    for j,v in enumerate([2,6,12]):
        polar(f,[.058+j*.331,.328,.222,.228],3+j,'Nested gap, %d h'%v,None,None,design=v)
    f.legend(handles=[Patch(fc=v,label=k) for k,v in zip(['No observation','Retained','Hidden','Fixed 1 h core'],['#e5e8eb','#397895','#f1cf97','#932d53'])],loc='center',bbox_to_anchor=(.5,.273),ncol=4,columnspacing=1.7)
    ax=f.add_axes([.092,.067,.366,.145]);bx=f.add_axes([.592,.067,.366,.145])
    panel(ax,6,'Reference coverage');panel(bx,7,'Distance to retained pixels')
    rows=[case['widths'] for case in m['cases'] if 'center' in case]
    cov=np.array([[v['coverage']*100 for v in r] for r in rows])
    ax.plot(W,cov.T,color='#c2ccd4',alpha=.65,lw=.55)
    ax.plot(W,cov.mean(0),'o-',color='#215975',ms=3.4)
    ax.axhline(50,color='#963d58',lw=.8,ls='--')
    for j,t in enumerate(W):
        ax.text(t,112,str(sum(r[j]['all_ok'] for r in rows)),ha='center',fontsize=7,color='#215975')
    ax.set_ylim(0,123);ax.set_yticks([0,25,50,75,100])
    ax.set_ylabel('Coverage (%)')
    for k,l,col,mk in [('full','50–90°','#215975','o-'),('band','60–80°','#be6427','s--')]:
        vals=np.array([[v[k]['deg1'][0] for v in r] for r in rows])
        bx.plot(W,vals.mean(0),mk,ms=3.4,color=col,label=l)
        bx.fill_between(W,*np.quantile(vals,[.25,.75],axis=0),color=col,alpha=.12,lw=0)
    bx.set_ylabel('Angular distance (°)');bx.legend(loc='upper left',borderpad=0)
    for x in [ax,bx]:axisw(x)
    f.text(.5,.008,'Counts above curves give eligible swaths. Distance is averaged over the fixed 1 h core. Shading shows the interquartile range.',ha='center',fontsize=7)
    export(f,1)

def fig3():
    job=m['jobs'].index([i,w,'A3'])
    with np.load(P if P.exists() else T/f'job{job:03}.npz') as z:
        pred={k:z[(f'{job}_' if P.exists() else '')+k] for k in 'CUIR'}
    pred['O']=np.where(K,Y,O)
    fields0=[Y,np.where(K,Y,nan)]+[np.where(S,pred[k],nan) for k in methods]
    vmax=np.ceil(max(np.nanmax(v) for v in fields0)*10)/10
    norm=PowerNorm(.5,vmin=0,vmax=vmax)
    f=plt.figure(figsize=(7.22,8.55))
    f.text(.5,.979,case['start']+' UTC    ·    F16 / '+case['case'][-8:]+'    ·    Centre %.1f MLT    ·    %d h gap'%(c,w),
           ha='center',size=8.5,weight='bold')
    for j,(title,x) in enumerate(zip(['Original SSUSI','Masked input','Conditional DDPM','Unconditional DDPM','Direct OVATION','Spatial interpolation','Residual interpolation'],fields0)):
        im=polar(f,[.057+(j%3)*.332,[.725,.46,.136][j//3],.222,.188],j,title,x,norm,outline=True)
    bar(f,im,[.198,.405,.604,.012])
    ax=f.add_axes([.393,.132,.224,.183])
    bx=f.add_axes([.728,.132,.224,.183])
    panel(ax,7,'Centre latitude');panel(bx,8,'Latitude profile')
    ix=order(c,w)
    hours=c-w/2+np.arange(2*w)*.5+.125
    tc,tf,valid=bins(Y,Q,c,w)
    loc=np.nanargmax((tf*np.cos(np.deg2rad(lat[B,None]))).sum(0))
    print('Figure 3',case['case'],case['start'],case['end'],c,w,valid.sum(),hours%24,'profile',hours[loc]%24)
    for k in methods+'Y':
        val=Y if k=='Y' else pred[k]
        y,profiles,_=bins(val,Q,c,w)
        print(k,y.round(3),round(np.nanmax(profiles[:,loc]),3),round(lat[B][np.nanargmax(profiles[:,loc])],3))
        ax.plot(hours,y,**style(k))
        bx.plot(lat[B],profiles[:,loc],markevery=6,**style(k))
    ax.set_xticks(np.arange(c-w/2,c+w/2+.1,2))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x%24:g}'))
    ax.set_xlim(c-w/2-.1,c+w/2+.1)
    ax.set_xlabel('MLT (h)');ax.set_ylabel('MLAT (°)',labelpad=1)
    ax.axvline(hours[loc],color='#6c7278',lw=.7,ls=':',zorder=0)
    bx.set_xlabel('MLAT (°)');bx.set_ylabel('Flux (erg cm$^{-2}$ s$^{-1}$)',labelpad=1)
    bx.set_xticks([60,65,70,75,80]);bx.set_ylim(bottom=0)
    bx.text(.96,.95,'%.3f h MLT'%(hours[loc]%24),transform=bx.transAxes,ha='right',va='top',fontsize=7)
    legend(f,'Y'+methods,.061)
    f.text(.5,.034,'Dashed rays bound the gap. Sand in b marks withheld data. Grey denotes absent support. Measured pixels outside the gap are retained.',ha='center',size=7)
    f.text(.5,.014,'Curves use complete 0.5 h bins from 60° to 80° MLAT. The dotted line marks the profile with the largest observed area-weighted flux.',ha='center',size=7)
    export(f,3)

def pointset(ax,g,zone,key,keys,ws,show_ci=True,sample='eligible'):
    ns=[]
    for j,k in enumerate(keys):
        rows=stats[(stats.group==g)&(stats.zone==zone)&(stats.method==k)&(stats.metric==key)&(stats['sample']==sample)].set_index('width').loc[ws]
        x=np.array(ws)+(j-(len(keys)-1)/2)*.115
        y=rows['mean'].values
        ns.append(rows.n.values)
        if show_ci:ax.vlines(x,rows.lo,rows.hi,color=color[k],lw=.75,alpha=.58)
        ax.plot(x,y,**style(k))
    axisw(ax,ws)
    ax.set_ylim(bottom=0)
    return np.array(ns)
def canvas():
    f=plt.figure(figsize=(7.26,5.6))
    axs=[f.add_axes([.081+.328*(j%3),.587-.413*(j//3),.229,.275]) for j in range(6)]
    legend(f,methods,.97)
    return f,axs
def fig2():
    f,axs=canvas()
    for j,title in enumerate(['Complete OVATION','Swath OVATION','Real SSUSI','Supported gap','Paired differences','Observation distance']):
        panel(axs[j],j,title)
    for j,g in enumerate(['A1','A2','A3','A3']):
        ax=axs[j]
        pointset(ax,g,'all' if j==3 else 'core1','rmse',methods if j>1 else 'CUI',W)
        ax.set_ylabel('RMSE',labelpad=2)
    for k in 'CI':
        common=stats[(stats.group=='A3')&(stats.zone=='all')&(stats['sample']=='common')&(stats.metric=='rmse')&(stats.method==k)].sort_values('width')
        axs[3].plot(W,common['mean'],ls=':',color=color[k],marker=marker[k],ms=3.4,mfc='white',lw=.9,mew=.8)
    ax,bx=axs[4:]
    for x in [ax,bx]:x.axhline(0,color='#737b82',ls='--',lw=.75)
    for j,k in enumerate('IR'):
        rows=stats.query("group=='A3' and zone=='core1' and metric=='rmse' and sample=='eligible' and method==@comparison",local_dict={'comparison':'C-'+k}).set_index('width').loc[W]
        loc=np.array(W)+(-.11 if j==0 else .11)
        ax.vlines(loc,rows.lo,rows.hi,color=color[k],lw=1.)
        ax.plot(loc,rows['mean'],linestyle='none',marker=marker[k],color=color[k],ms=3.5)
        q=df.query("group=='A3' and zone=='core1'").pivot(index=['event','width','distance'],columns='method',values='rmse').reset_index()
        delta=q.C-q[k]
        bx.scatter(q.distance,delta,s=6,marker=marker[k],color=color[k],alpha=.42,lw=0)
    axisw(ax)
    for x in [ax,bx]:x.set_ylabel('ΔRMSE',labelpad=1.5)
    bx.set_xlabel('Angular distance (°)');bx.xaxis.set_major_locator(MaxNLocator(4))
    f.text(.5,.091,'a–c, e–f   Fixed 1 h core (23 swaths).     d   Supported gap (23 swaths through 8 h, 16 at 12 h).     Bars show 95% bootstrap intervals.',ha='center',size=7)
    f.text(.5,.06,'d   Open symbols show conditional DDPM and spatial interpolation on the same 16 swaths at all widths.',ha='center',size=7)
    f.text(.5,.026,'e–f   Conditional minus spatial or residual interpolation. Each point in f is one swath and gap width. RMSE in erg cm$^{-2}$ s$^{-1}$.',ha='center',size=7)
    export(f,2)
def fig4():
    f,axs=canvas()
    for j,(title,key,yl) in enumerate([('Centre latitude','common_center_mae','MAE (°)'),('Latitudinal trend','common_trend_mae','MAE (° h$^{-1}$)'),('Auroral overlap','iou','IoU'),('Regional flux','area_flux_abs','Absolute error'),('Peak flux','peak_abs','Absolute error'),('Missed aurora','miss','Miss fraction')]):
        ax=axs[j]
        panel(ax,j,title)
        ns=pointset(ax,'A3','core2',key,methods,W[1:])
        print(key,ns)
        ax.set_ylabel(yl,labelpad=2)
        ax.set_ylim(top=ax.get_ylim()[1]*(1.25 if j==2 else 1.14))
        for t,col in zip(W[1:],ns.T):
            n=str(int(min(col))) if min(col)==max(col) else '%d–%d'%(min(col),max(col))
            ax.text(t+(0.65 if j==2 and t==2 else 0),.94-(.085 if j==2 and t in [4,8] else 0),n,fontsize=6.5,transform=ax.get_xaxis_transform(),ha='center',color='#364852')
    f.text(.5,.076,'Fixed 2 h core. Counts indicate contributing swaths. Bars show 95% bootstrap intervals. Overlap and misses use a flux threshold of 0.2.',ha='center',size=7)
    f.text(.5,.042,'a–b   Shared valid profiles.     d   Absolute integrated error divided by supported area.     d–e   Flux in erg cm$^{-2}$ s$^{-1}$.',ha='center',size=7)
    export(f,4)
if __name__=='__main__':
    m=read(H);data=dict(np.load(Z))
    i,w=m['figure'];case=m['cases'][i];c=case['center']
    Y,O,S=[data[x][i] for x in ('Y','O','S')]
    K,Q=[data[x][i,W.index(w)] for x in ('K','Q')]
    if len(sys.argv)==1 or '1' in sys.argv:geometry_table();fig1()
    if len(sys.argv)==1 or '3' in sys.argv:fig3()
    if len(sys.argv)==1 or set(sys.argv)&{'2','4'}:
        df=pd.read_csv(R/'metrics.csv')
        stats=pd.read_csv(R/'statistics.csv',low_memory=False)
        stats=stats[stats.year=='both']
        if len(sys.argv)==1 or '2' in sys.argv:fig2()
        if len(sys.argv)==1 or '4' in sys.argv:fig4()
