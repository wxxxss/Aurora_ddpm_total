# 实验 4 补充四图
# 方法　从轨道统计和个例绘制轨迹恢复、轨迹技巧、相对 OVATION 的结构增益及观测贡献。
# 图件　归档图见 figures/supp/（Exp4_Supp_Fig01_Trajectory_Recovery.png, Exp4_Supp_Fig02_Trajectory_Skill.png, Exp4_Supp_Fig03_OVATION_Structural_Gain.png, Exp4_Supp_Fig04_Observation_Contribution.png）。
# 来源　paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/supplementary/code/figures.py

"""From supplementary: python -B code/figures.py [1 2 3 4]. Rebuild temporary analysis if absent."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/supplementary/code/figures.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

from analyse import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm,ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FuncFormatter
from PIL import Image
if not (tmp/'res.pkl').exists():compute()
results=table('res')
files=["Exp4_Supp_Fig01_Trajectory_Recovery.png","Exp4_Supp_Fig02_Trajectory_Skill.png","Exp4_Supp_Fig03_OVATION_Structural_Gain.png","Exp4_Supp_Fig04_Observation_Contribution.png"]
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans','DejaVu Sans'],'font.size':8,
 'axes.labelsize':8,'xtick.labelsize':7.2,'ytick.labelsize':7.2,'legend.fontsize':7.6,
 'axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#626970',
 'text.color':'#192532','axes.labelcolor':'#192532','xtick.color':'#364450','ytick.color':'#364450',
 'xtick.major.size':2.5,'ytick.major.size':2.5,'lines.linewidth':1.12,'legend.frameon':False,
 'savefig.facecolor':'white','axes.unicode_minus':True})
colors=dict(zip('YCUOIRPF',['#222222','#0072B2','#56B4E9','#777777','#D55E00','#009E73','#CC79A7','#383e44']))
labels=dict(zip('YCUOIRPF',['SSUSI','Conditional','Unconditional','OVATION','Spatial','Residual','No SSUSI','Flat']))
marks=dict(zip('YCUOIRPF',['o','o','s','^','D','v','P','']))
styles=dict(zip('YCUOIRPF',['-','-','--','-.',':','--','-.','--']))
def kw(k):return dict(color=colors[k],marker=marks[k],ls=styles[k],ms=3.5,mec='white',mew=.35,label=labels[k])
def legend(f,ks,y):
    f.legend(handles=[Line2D([],[],**kw(k)) for k in ks],loc='center',bbox_to_anchor=(.5,y),ncol=len(ks),columnspacing=1.35,handlelength=2.6,handletextpad=.4)
def export(f,num):
    p=L/'figures'/files[num-1]
    f.savefig(p,dpi=600,metadata={'Software':'Matplotlib'})
    plt.close(f)
    with Image.open(p) as im:
        im.load();print(p.name,im.size,p.stat().st_size,a.sha(p))
def panel(ax,j,title,pol=False):
    y=1.21 if pol else 1.115
    ax.text(-.089 if pol else (-.14 if j==9 else -.16),y,chr(97+j),weight='bold',size=11,transform=ax.transAxes,va='center')
    ax.text(.53 if pol else -.012,y,title,weight='bold',size=8.25,ha='center' if pol else 'left',va='center',transform=ax.transAxes)
    if not pol:
        ax.set_axisbelow(True);ax.grid(axis='y',color='#e0e4e7',lw=.5)
        ax.yaxis.set_major_locator(MaxNLocator(4))
def gapx(ax):
    ax.set_xticks(W);ax.set_xlim(1.35,12.65);ax.set_xlabel('Gap width (h MLT)',labelpad=1)
def stamp(f,i,y):
    f.text(.5,y,cases[i]['case'][-8:]+'    ·    '+cases[i]['start']+' UTC    ·    %.1f MLT    ·    8 h gap'%cases[i]['center'],ha='center',weight='bold',size=8.5)
def example(f,i,y,j,s4=False):
    q,c,n,lines,vis,im=centres(i,8,'all')
    times=c-4+.125+np.arange(16)*.5
    k0,_=masks(i,8);s=data['S'][i];area=s&~k0
    keys='YPCOR' if s4 else 'YMCOR'
    titles=['Observed','No SSUSI' if s4 else 'Masked input','Conditional','OVATION','Residual']
    fields=[np.where(s if k=='Y' or not s4 else area,im[k],np.nan) if k!='M' else np.where(k0,im['Y'],np.nan) for k in keys]
    top=np.ceil(max(np.nanmax(x) for x in fields)*10)/10
    norm=PowerNorm(.5,0,top)
    th=(np.arange(97)-.5)*np.pi/48
    radius=np.clip((np.arange(81)-.5)*40/79,0,40)
    for u,(k,x) in enumerate(zip(keys,fields)):
        width=.155;ht=width*f.get_figwidth()/f.get_figheight()
        ax=f.add_axes([.023+u*.2,y,width,ht],projection='polar')
        ax.set_theta_zero_location('S');ax.set_theta_direction(1)
        ax.grid(False);ax.set_facecolor('#e4e8eb')
        pic=ax.pcolormesh(th,radius,x[::-1],shading='flat',norm=norm,cmap='viridis')
        if k=='M' or (s4 and k!='Y'):
            shade=area if k=='M' else k0
            ax.pcolormesh(th,radius,np.where(shade,1.,np.nan)[::-1],shading='flat',cmap=ListedColormap(['#efc789' if k=='M' else '#fff9ef']))
        ax.set_ylim(0,40);ax.set_xticks(np.arange(4)*np.pi/2,labels=['00','06','12','18'])
        ax.set_yticks([10,20,30]);ax.set_yticklabels([]);ax.tick_params(axis='x',pad=-3,labelsize=6.4)
        ax.grid(color='#949da6',lw=.42,alpha=.65)
        angle=(c+8)%24*np.pi/12
        for r in (10,20,30):ax.text(angle,r,str(90-r)+'°',size=5.5,va='center',ha='center',bbox=dict(fc='white',ec='none',pad=.2,alpha=.72))
        for t in [c-4.125,c+3.875]:
            ax.plot([t*np.pi/12]*2,[0,40],lw=1,color='white')
            ax.plot([t*np.pi/12]*2,[0,40],ls='--',lw=.62,color='#25303b')
        if k!='M':
            for z in (['Y'] if k=='Y' else ['Y',k]):
                line=np.where(np.isfinite(lines['Y']),lines[z],np.nan)
                ax.plot(times*np.pi/12,90-line,color='black',lw=1.25,alpha=.6)
                ax.plot(times*np.pi/12,90-line,color='white' if z=='Y' else '#ffb75c',ls='--' if z=='Y' else '-',lw=.85)
        panel(ax,j+u,titles[u],True)
    cb=f.colorbar(pic,cax=f.add_axes([.225,y-.043,.55,.010]),orientation='horizontal')
    cb.set_ticks(np.linspace(0,top,6))
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda t,_:f'{t:.1f}'))
    cb.set_label('Electron energy flux (erg cm$^{-2}$ s$^{-1}$)   ·   square-root scale',labelpad=.2,fontsize=7.3)
    cb.outline.set_visible(False)
    return lines,times
def curve(ax,lines,hours,ks,delta=False):
    ref=lines['Y']
    valid=np.where(np.isfinite(ref))[0]
    if delta:ax.axhline(0,ls='--',lw=.85,color=colors['F'])
    for k in ks:
        p=np.where(np.isfinite(ref),lines[k],np.nan)
        ax.plot(hours[1:-1] if delta else hours,slope(p) if delta else p,**kw(k))
    ax.set_xlim(hours[valid[0]]-.15,hours[valid[-1]]+.15)
    ax.set_xticks(hours[valid][::2])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x%24:.3f}'))
    ax.set_ylabel('ΔMLAT (° per h)' if delta else 'Centre MLAT (°)',labelpad=1)
    ax.set_xlabel('MLT (h)',labelpad=.15)
    if delta:
        ax.margins(y=.22)
        for ty,s in [(1,'Poleward'),(0,'Equatorward')]:
            ax.text(.99,ty,s,transform=ax.transAxes,ha='right',va='top' if ty else 'bottom',size=6.8,color='#505862')
def s1():
    f=plt.figure(figsize=(8.35,9.05))
    for r,i in enumerate(plan['examples']):
        off=.469*r
        stamp(f,i,.979-off)
        lines,hours=example(f,i,.79-off,7*r)
        for u,title in enumerate(['Energy-weighted centre latitude','Change over 1 h of MLT']):
            ax=f.add_axes([.079+.493*u,.554-off,.397,.131])
            panel(ax,7*r+5+u,title);curve(ax,lines,hours,'IOC RY'.replace(' ',''),u)
    legend(f,'YCOIRF',.032)
    f.text(.5,.008,'Grey shows missing support. Sand marks hidden inputs. Dashed white and solid amber arcs trace observed and predicted centres.',ha='center',size=7.1)
    export(f,1)
def axes6():
    f=plt.figure(figsize=(8.1,5.92))
    return f,[f.add_axes([.079+.331*(j%3),.59-.415*(j//3),.23,.282]) for j in range(6)]
def get(key,k,metric,ws=W,z='core',mode='pos'):
    t=results
    return t[(t.z==z)&(t['mode']==mode)&(t['keys']==key)&(t.k==k)&(t.metric==metric)].set_index('w').reindex(ws)
def error(ax,x,tab,k,connect=True):
    ax.vlines(x,tab.lo,tab.hi,color=colors[k],lw=.74,alpha=.68)
    ax.plot(x,tab.m,**{**kw(k),**({} if connect else {'ls':'none','ms':4.4})})
def s2():
    f,axs=axes6()
    legend(f,'CUOIRF',.967)
    for j,(metric,title,unit) in enumerate([('center','Centre latitude','MAE (°)'),('trend','One-hour variation','MAE (° per h)'),('skill','Skill relative to flat','Trajectory skill'),('acc','Direction recovered','Fraction correct'),('ratio','Variation amplitude','Predicted / observed'),('shape','Demeaned shape','MAE (°)')]):
        ax=axs[j];panel(ax,j,title)
        for ix,k in enumerate('CUOIR'):
            tab=get('CUOIR',k,metric)
            error(ax,np.array(W)+(ix-2)*.155,tab,k)
        if j==1:
            t=get('CUOIR','C','flat');error(ax,np.array(W),t,'F')
        if j in (2,4):ax.axhline(float(j==4),lw=.9,color=colors['F'],ls='--')
        if j!=2:ax.set_ylim(bottom=0)
        if j==3:ax.set_ylim(0,1)
        ax.set_ylabel(unit);gapx(ax)
        ax.set_ylim(top=ax.get_ylim()[1]+np.ptp(ax.get_ylim())*.16)
        for w,n in zip(W,tab.n):ax.text(w,.945,str(int(n)),transform=ax.get_xaxis_transform(),ha='center',fontsize=7)
    f.text(.5,.079,'Fixed 2 h core, shared five-method support. Counts give contributing swaths. Bars show 95% stratified bootstrap intervals.',ha='center',fontsize=7.5)
    f.text(.5,.042,'d   Only observed changes above 0.25° in magnitude enter the denominator. Flat predictions count as failures.',ha='center',fontsize=7.5)
    export(f,2)
def smalllegend(f,items,y):
    f.legend(handles=[Line2D([],[],**{**kw(k),'label':name,'ls':'none','ms':5}) for k,name in items],
       loc='center',bbox_to_anchor=(.5,y),ncol=len(items),handletextpad=.18,columnspacing=1)
def s3():
    f,axs=axes6()
    smalllegend(f,[('O','Over OVATION'),('R','Over residual'),('I','Over spatial'),('U','Over unconditional')],.968)
    ws=[6,8,12]
    for j,(metric,title,unit) in enumerate([('center','Centre error reduction','Gain (°)'),('trend','Trajectory error reduction','Gain (° per h)'),('acc','Direction accuracy gain','Gain in fraction correct')]):
        ax=axs[j];panel(ax,j,title)
        ax.axhline(0,color='#666',ls='--',lw=.7)
        for u,k in enumerate('ORIU'):
            t=get('C'+k,'gain',metric,ws)
            error(ax,np.arange(3)+(u-1.5)*.175,t,k,False)
        ax.set_xticks(range(3),labels=ws); ax.set_xlim(-.55,2.55)
        ax.set_xlabel('Gap width (h MLT)',labelpad=1)
        ax.set_ylabel(unit,labelpad=1)
        for j2,w in enumerate(ws):
            ns='/'.join(str(int(get('C'+k,'gain',metric,ws).loc[w,'n'])) for k in 'ORIU')
            ax.text(j2,.958,ns,transform=ax.get_xaxis_transform(),ha='center',fontsize=6.1)
        ax.set_ylim(top=ax.get_ylim()[1]+np.ptp(ax.get_ylim())*.2)
    ax=axs[3];panel(ax,3,'OVATION directions')
    tr=table('transitions');tr=tr[tr.z=='core']
    for k in 'CR':
        for correct,mark in [(False,'o'),(True,'x')]:
            u=tr[(tr.O=='hit')==correct].copy()
            u['rate']=(u[k]=='hit')!=correct
            ss=u.groupby(['w','i']).rate.mean()
            for l,w in enumerate(ws):
                vals=ss.loc[w]; r=describe(vals.index,vals.values[:,None])
                off=(-.22 if k=='C' else .08)+.135*correct
                ax.plot(l+off,r['m'],color=colors[k],marker=mark,ms=4,ls='none')
                ax.vlines(l+off,r['lo'],r['hi'],color=colors[k],lw=.85)
    ax.text(.5,.94,'6 wrong  /  22 correct per gap',transform=ax.transAxes,ha='center',size=6.8);ax.set_ylim(-.06,1.03);ax.set_xlim(-.5,2.5);ax.set_xticks(range(3),labels=ws)
    ax.set_xlabel('Gap width (h MLT)',labelpad=1);ax.set_ylabel('Swath-mean fraction')
    ax=axs[4];panel(ax,4,'Overlap gain')
    ax.axhline(0,color='#666',ls='--',lw=.7)
    for j,metric in enumerate(['iou','iou5','iou10']):
        for l,k in enumerate('OR'):
            tab=get('C'+k,'gain',metric,ws)
            error(ax,np.arange(3)+(j-1)*.24+(l-.5)*.095,tab,k,False)
    ax.set_xticks(range(3),labels=ws);ax.set_xlim(-.53,2.53)
    ax.set_xlabel('Gap width (h MLT)',labelpad=1);ax.set_ylabel('ΔIoU');ax.set_ylim(top=.09)
    for j,w in enumerate(ws):
        pairs=[int(get('C'+k,'gain',metric,ws).loc[w,'n']) for k in 'OR' for metric in ['iou','iou5','iou10']]
        ax.text(j,.946,'n=%d–%d'%(min(pairs),max(pairs)),ha='center',transform=ax.get_xaxis_transform(),fontsize=6.3)
    ax=axs[5];panel(ax,5,'Detection and false area')
    for k in 'COR':
        x=get(k,k,'fa',ws).m.values;y=get(k,k,'rec',ws).m.values
        ax.plot(x,y,**kw(k))
        for l,(xx,yy) in enumerate(zip(x,y)):
            if k=='O' and l!=2:continue
            ax.annotate('6–12' if k=='O' else str(ws[l]),(xx,yy),xytext=(2,4),textcoords='offset points',fontsize=6.8,color=colors[k])
    ax.margins(x=.24,y=.32)
    ax.set_xlabel('False area fraction',labelpad=1);ax.set_ylabel('Recall')
    f.text(.5,.094,'a–c   Swath counts follow legend order. Positive gains favour conditional DDPM. Bars show paired 95% intervals for gains.',ha='center',size=7.3)
    f.text(.5,.061,'d   Circles indicate corrected directions and crosses indicate spoiled directions. Blue shows conditional DDPM and green shows residual fusion.',ha='center',size=7.2)
    f.text(.5,.028,'e   Each cluster shows thresholds 0.2, 0.5 and 1.0 from left to right.     f   Labels show gap hours at the 0.2 threshold.',ha='center',size=7.3)
    export(f,3)
def s4():
    f=plt.figure(figsize=(8.35,7.55))
    i=plan['examples'][0]
    stamp(f,i,.977)
    x,h=example(f,i,.746,0,True)
    ax=f.add_axes([.083,.407,.388,.207])
    panel(ax,5,'Centre latitude in the hidden sector')
    curve(ax,x,h,'OPRCY')
    legend(f,'YPCOR',.335)
    ax=f.add_axes([.576,.407,.391,.207]);panel(ax,6,'One-hour variation')
    curve(ax,x,h,'OPRCY',True)
    for j,(metric,title,yl) in enumerate([('center','Centre improvement','Error reduction (°)'),('trend','Trajectory improvement','Error reduction (° per h)'),('center','Gain by distance','Centre error reduction (°)')]):
        ax=f.add_axes([.081+j*.33,.103,.229,.154]);panel(ax,7+j,title)
        ax.axhline(0,color='#65696d',lw=.75,ls='--')
        for u,k in enumerate('CR'):
            if j<2:
                t=get('PCOR','gain',metric)
                y=t['gD' if k=='C' else 'gR']
                ax.plot(np.arange(5)+(u-.5)*.1,y,**kw(k))
            else:
                t=get('CP' if k=='C' else 'RO','gain',metric,range(5),z='all',mode='distance')
                error(ax,np.arange(5)+(u-.5)*.13,t,k)
        ax.set_xticks(range(5),labels=W if j<2 else ['0–5','5–10','10–15','15–20','≥20'])
        ax.set_xlim(-.39,4.39)
        ax.set_ylabel('Gain (°)' if j==2 else yl,labelpad=1);ax.set_xlabel('Gap width (h MLT)' if j<2 else 'Mean bin distance (°)',labelpad=1)
    f.text(.5,.038,'a–e   Grey denotes missing support. Cream excludes retained pixels. White and amber traces show observed and predicted centres.',ha='center',size=7.2)
    f.text(.5,.012,'h–j   Blue shows the gain from adding SSUSI to DDPM and green to OVATION. h–i use the fixed core. j uses full profiles with 95% intervals.',ha='center',size=7.2)
    export(f,4)
if __name__=='__main__':
    for n in map(int,sys.argv[1:] or [1,2,3,4]):[s1,s2,s3,s4][n-1]()
