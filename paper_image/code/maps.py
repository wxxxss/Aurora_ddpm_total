"""Black polar grids and satellite holdouts. MLT midnight is down, dawn is right."""
from art import *
from scipy.interpolate import LinearNDInterpolator,NearestNDInterpolator
from matplotlib.lines import Line2D
import sys
def xy(hour,r):
    return np.sin(hour*np.pi/12)*r,-np.cos(hour*np.pi/12)*r
def polar(ax,y,cmap,norm,style='light',hide=None,c=None):
    dark=style=='dark'
    ax.set_aspect('equal');ax.axis('off')
    coord=np.linspace(-40,40,850)
    x,z=np.meshgrid(coord,coord)
    r=np.hypot(x,z);a=(np.arctan2(x,-z)*48/np.pi)%96
    t=(40-r)*79/40
    val,ok=periodic(y,t,a)
    rgb=cmap(norm(val))[:,:,:3]
    rgb[~ok]=colors.to_rgb('#060608' if dark else '#e2e7ec')
    if hide is not None:
        _,mark=periodic(np.where(hide,1.,np.nan),t,a)
        rgb[mark]=colors.to_rgb('#f4d59c' if not dark else '#272934')
    rgb[r>40]=1
    ax.imshow(rgb,origin='lower',extent=(-40,40,-40,40),interpolation='antialiased')
    col='#c2c9d5' if dark else '#758397'
    for rd in np.arange(5 if dark else 10,40,5 if dark else 10):
        ax.add_patch(plt.Circle((0,0),rd,fc='none',ec=col,lw=.53,alpha=.67 if dark else .50))
    for h in np.arange(0,24,1 if dark else 3):
        ax.plot(*xy(h,np.array([0,40])),lw=.54 if dark else .4,color=col,alpha=.65 if dark else .44)
    ax.add_patch(plt.Circle((0,0),40,fc='none',ec=ink,lw=.61))
    for h in (0,6,12,18):
        ax.text(*xy(h,44.8),f'{h:02}',ha='center',va='center',color=ink,fontsize=10 if dark else 9)
    if c is not None:
        for h in (c-4,c+4):
            for color,width in [('white',1.35),('#152139',.85)]:
                ax.plot(*xy(h,np.array([0,40])),color=color,lw=width,ls=(0,(3,2.6)))
    if not dark:
        for rd in (10,20,30):
            ax.text(*xy(10,rd),str(90-rd)+'°',color=ink,fontsize=6.7,ha='center',va='center',bbox=dict(boxstyle='round,pad=.10',fc='white',ec='none',alpha=.78))
    ax.set(xlim=(-49,49),ylim=(-49,49))
def sim(k):
    rows,u=inputs(k);i=3
    y=u['truth'][i];v=u['known'][i]
    pred=[p['observed'][i] for p in predictions(k)]
    cmap=colors.LinearSegmentedColormap.from_list('arc',[(0,'#020204'),(.04,'#030306'),(.12,'#060a64'),(.23,'#002eff'),(.39,'#00c9ff'),(.51,'#72ffc4'),(.65,'#fcff48'),(.83,'#ff6500'),(1,'#d30707')],512)
    norm=colors.Normalize(0,5)
    f=plt.figure(figsize=(9,10.85))
    label(f,.5,.975,rows[i]['utc']+' UTC    ·    8 h MLT',11,True)
    for j,(name,x) in enumerate(zip(['OVATION Prime','Masked input','Conditional DDPM','Unconditional DDPM'],[y,np.where(v,y,np.nan),*pred])):
        top=.93-.416*(j//2);left=.026+.49*(j%2)
        label(f,left+.022,top,chr(97+j),14,True,ha='left')
        label(f,left+.229,top,name,12,True)
        ax=panel(f,left,top-.391,.458,.38)
        polar(ax,x,cmap,norm,'dark',~v if j==1 else None)
    scale(f,[.221,.071,.558,.014],cmap,norm,list(range(6)),'Electron energy flux  ('+unit+')',ext='max' if max(np.max(z) for z in [y,*pred])>5 else 'neither')
    save(f,result/'ovation'/str(1997 if k=='polar' else 2006))
def interpolate(y,v):
    r,hh=np.meshgrid(90-lat,mlt,indexing='ij')
    pts=np.stack(xy(hh,r),axis=-1)
    # No information from held-out pixels enters either fit.
    values=LinearNDInterpolator(pts[v],y[v])(pts)
    nan=~np.isfinite(values)
    values[nan]=NearestNDInterpolator(pts[v],y[v])(pts[nan])
    return np.where(v,y,values)
def profile_arrays(y,v,c,models):
    ind=np.flatnonzero(b)
    cols=(np.arange(32)+int(c*4)-16)%96
    support=np.isfinite(y)&~v&b[:,None]
    series=[]
    for f in models:
        g=np.where(support,f,np.nan)[ind][:,cols]
        g=g.reshape(len(ind),16,2)
        count=np.isfinite(g).sum(axis=2)
        f2=np.nansum(g,axis=2)/np.maximum(count,1)
        f2[count==0]=np.nan
        total=np.nansum(f2,axis=0)
        cent=np.nansum(f2*lat[ind,None],axis=0)/np.maximum(total,1.e-9)
        cent[(total<1.e-5)|((count>0).sum(axis=0)<8)]=np.nan
        series.append((cent,f2))
    idx=int(np.argmax(np.nansum(series[0][1],axis=0)))
    return series,idx
case_index={'polar':8,'ssusi':25}
def holdout(k):
    rows,u=inputs(k);i=case_index[k]
    row=rows[i];c=row['c'];y=u['truth'][i];v=u['known'][i];s=np.isfinite(y)
    obs=np.where(v,y,np.nan);hidden=s&~v
    p1,p2=[p['observed'][i] for p in predictions(k)]
    direct=np.where(v,y,u['ref'][i])
    spatial=interpolate(y,v)
    fields=[y,obs,p1,p2,direct,spatial]
    f=plt.figure(figsize=(11.5,13.25))
    vmax=20 if k=='polar' else 28
    norm=colors.PowerNorm(.5,0,vmax)
    cm=plt.cm.viridis
    caption=names[k]+'     ·     '+row['utc'][:19]+' UTC     ·     '+f'Centre {c:g} MLT     ·     8 h gap'
    label(f,.5,.972,caption,12,True)
    x0=[.016,.342,.668]
    for j,(name,data) in enumerate(zip(['Original '+('Polar' if k=='polar' else 'SSUSI'),'Masked input','Conditional DDPM','Unconditional DDPM','Direct OVATION','Spatial interpolation'],fields)):
        top=.929-.282*(j//3);left=x0[j%3]
        label(f,left+.017,top,chr(j+97),14,True)
        label(f,left+.154,top,name,11,True)
        polar(panel(f,left+.012,top-.258,.284,.246),np.where(s,data,np.nan),cm,norm,hide=hidden if j==1 else None,c=c)
    scale(f,[.239,.368,.522,.010],cm,norm,([0,1,4,10,20] if k=='polar' else [0,1.4,5.6,14,28]),'Electron energy flux  ('+unit+')',ext='max' if np.nanmax(y)>vmax else 'neither')
    for j,title in enumerate(['Conditional − unconditional','Centre latitude','Latitude profile']):
        label(f,x0[j]+.017,.285,'ghi'[j],14,True)
        label(f,x0[j]+.160,.285,title,10.7,True)
    res=np.where(hidden,p1-p2,np.nan)
    lim=max(.5,np.ceil(np.nanmax(abs(res))*2)/2)
    rn=colors.Normalize(-lim,lim)
    rc=colors.LinearSegmentedColormap.from_list('signed',['#163e8a','#5496d2','#faf8ef','#e2875c','#9d231b'])
    polar(panel(f,.035,.084,.259,.188),res,rc,rn,c=c)
    scale(f,[.069,.079,.194,.008],rc,rn,[-lim,0,lim],r'$\Delta$ flux  ('+unit+')',fs=8)
    hs=panel(f,.393,.100,.24,.15)
    ps=panel(f,.715,.100,.246,.15)
    series,idx=profile_arrays(y,v,c,[y,p1,p2,direct,spatial])
    xx=np.arange(16)*.5+c-4+.125
    cols=['#151a21','#0075be','#d55b26','#687989','#139276']
    style=['-','-','--',':','-.']
    for j,(cent,pf) in enumerate(series):
        for a,x,z in [(hs,xx,cent),(ps,lat[b],pf[:,idx])]:
            a.plot(x,z,ls=style[j],color=cols[j],marker='o' if a==hs else None,ms=2.9,lw=1.85 if j==0 else 1.55,zorder=8-j)
    for a in [hs,ps]:
        a.tick_params(labelsize=8.8,colors=ink);a.grid(axis='y',color='#d9e0e6',lw=.58)
        a.spines['left'].set_color('#9caabb');a.spines['bottom'].set_color('#9caabb')
        a.margins(x=.025,y=.1)
    hs.axvline(xx[idx],color='#96a2af',ls=(0,(2,2)),lw=1)
    hs.set_xticks(np.arange(c-4,c+5,2));hs.set_xticklabels([f'{x%24:g}' for x in hs.get_xticks()])
    hs.set_xlabel('MLT (h)');hs.set_ylabel('MLAT (°)')
    ps.set_xticks([60,65,70,75,80]);ps.set_xlabel('MLAT (°)');ps.set_ylabel('Flux ('+unit+')',fontsize=9);ps.set_ylim(bottom=0)
    ps.text(.965,.965,f'{xx[idx]%24:g} MLT',ha='right',va='top',transform=ps.transAxes,fontsize=9,bbox=dict(fc='white',ec='none',alpha=.8))
    handles=[Line2D([],[],color=h,ls=l,lw=2) for h,l in zip(cols,style)]
    f.legend(handles,['Observed','Conditional','Unconditional','OVATION','Spatial'],ncol=5,loc='lower center',bbox_to_anchor=(.5,.001),frameon=False,fontsize=10)
    np.savez(C/k/'profiles.npz',index=i,mlt=xx%24,latitude=lat[b],centres=[a[0] for a in series],profiles=[a[1][:,idx] for a in series],profile_mlt=xx[idx]%24,residual=res)
    save(f,result/'holdout'/k)
if __name__=='__main__':
    for k in names:
        if 'sim' in sys.argv:sim(k)
        if 'holdout' in sys.argv:holdout(k)
