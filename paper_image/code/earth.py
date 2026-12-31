"""Polar and SSUSI over the Figure 4 Natural Earth globe, with 120 km AACGM-v2 registration."""
from art import *
import aacgmv2,sys
import cartopy.crs as ccrs
from cartopy.feature.nightshade import Nightshade
from functools import lru_cache

night='#000000'
green=colors.LinearSegmentedColormap.from_list('oval',['#00230b','#005110','#00860b','#27c911','#b7fa11','#ffef00','#ff9c00','#ff4109','#ff170c'],512)
N=1212
projection=ccrs.Orthographic(110.,90.)
extent=(*projection.x_limits,*projection.y_limits)
background=D/'background_img/natural-earth-1_large2048px.png'

@lru_cache(maxsize=1)
def planet():
    # Use the same projection, Natural Earth raster and layer order as
    # evaluation/02_polar/code/redraw_polar_figures.py:225-235.
    x=np.linspace(*projection.x_limits,N,endpoint=False)+np.ptp(projection.x_limits)/(2*N)
    xx,yy=np.meshgrid(x,x[::-1])
    lon,lat,_=ccrs.PlateCarree().transform_points(projection,xx,yy).transpose(2,0,1)
    return lat,lon,plt.imread(background)

def globe(t):
    la,lo,base=planet()
    # Transform the geographical grid for this UTC, interpolating magnetic
    # Cartesian components to keep the oval continuous across 00 MLT.
    phi=np.linspace(30,90,181); lam=np.linspace(-180,180,541)
    aa,bb=np.meshgrid(phi,lam,indexing='ij')
    ml,mlo,_=aacgmv2.convert_latlon_arr(aa.ravel(),bb.ravel(),np.full(aa.size,120.),t,method_code='G2A')
    ang=(mlo/15+float(aacgmv2.convert_mlt(0,t)[0]))*np.pi/12
    coords=[(np.nan_to_num(la)-30)*3,(np.nan_to_num(lo)+180)*1.5]
    def mapto(f):
        return nd.map_coordinates(f.reshape(aa.shape),coords,order=1,mode='nearest')
    X=mapto((90-ml)*np.cos(ang));Y=mapto((90-ml)*np.sin(ang))
    i=(40-np.hypot(X,Y))*79/40
    i=np.where((la>30)&np.isfinite(i),i,-10)
    j=np.nan_to_num(np.arctan2(Y,X)*48/np.pi)%96
    return base,t,i,j

def draw(ax,params,y,norm,outline=None):
    base,t,i,j=params
    ax.set_global()
    ax.set_facecolor(night)
    ax.imshow(base,origin='upper',transform=ccrs.PlateCarree(),extent=[-180,180,-90,90],zorder=0)
    ax.gridlines(linestyle='dashed',alpha=.3,color='white')
    ax.coastlines('50m',color='white',alpha=.5,linewidth=.5)
    ax.add_feature(Nightshade(t,alpha=.4))
    v,valid=periodic(y,i,j)
    rgba=green(norm(v),bytes=True)
    rgba[:,:,3]=np.rint(255*np.clip((v-.055)/.18,0,1)*valid).astype('uint8')
    ax.imshow(rgba,origin='upper',extent=extent,transform=projection,zorder=3,interpolation='antialiased')
    if outline is not None:
        _,mask=periodic(np.where(outline,1.,np.nan),i,j)
        ax.contour(mask.astype(float),origin='upper',extent=extent,transform=projection,
                   levels=[.5],colors=['#ff3835'],linewidths=1.08,antialiased=True,zorder=4)
    ax.set_axis_off()
def rowtag(row):
    return utc(row['t']).strftime('%d %b %Y   ·   %H:%M:%S UTC')
def data(k):
    rows,u=inputs(k);r=rows[0]
    f=plt.figure(figsize=(9.4,6.15),facecolor=night)
    params=globe(utc(r['t']));norm=colors.PowerNorm(.55,0,28)
    for i,(title,y) in enumerate(zip([names[k],'OVATION Prime'],[u['truth'][0],u['ref'][0]])):
        x=.015+.5*i; w=.47
        label(f,x+w/2,.94,title,14,True,'white')
        draw(panel(f,x,.185,w,w*9.4/6.15,projection=projection),params,y,norm)
    label(f,.5,.158,rowtag(r),10,False,'#c9dbe8')
    scale(f,[.226,.104,.548,.018],green,norm,[0,1,4,9,16,25,28],'Electron energy flux  ('+unit+')','white','max')
    save(f,F/'data_image'/k)
def recon(k,mode='conditional'):
    index=modes.index(mode)
    suffix='' if mode=='conditional' else '_unconditional'
    rows,u=inputs(k);rec=predictions(k)[index]['observed']
    figs=[plt.figure(figsize=(12,10.48),facecolor=night) for _ in range(2)]
    norm=colors.PowerNorm(.78,0,9)
    for n in range(2):
        ix=n+1;r=rows[ix];params=globe(utc(r['t']))
        for version,f in enumerate(figs):
            line=.899-.407*n
            label(f,.5,line,('Quiet' if n==0 else 'Strong')+r'   ·   $V_{\mathrm{sw}}$ = '+str(round(r['wind'][3]))+r' km s$^{-1}$   ·   '+rowtag(r),11,False,'#d8e7f0')
            for j,y in enumerate([u['truth'][ix],rec[ix],u['ref'][ix]]):
                x=.017+j*.33;w=.306
                if not n:label(f,x+w/2,.963,[names[k],mode.capitalize()+' DDPM','OVATION Prime'][j],14,True,'white')
                draw(panel(f,x,line-.379,w,w*12/10.48,projection=projection),params,y,norm,~u['known'][ix] if version and j==1 else None)
    for v,f in enumerate(figs):
        scale(f,[.292,.066,.416,.012],green,norm,[0,1,2,3,5,7,9],'Electron energy flux  ('+unit+')','white','max')
        save(f,result/'reconstruction'/(k+suffix+('_outline' if v else '')))
if __name__=='__main__':
    for k in names:
        if 'data' in sys.argv:data(k)
        if 'recon' in sys.argv:recon(k)
        if 'unconditional' in sys.argv:recon(k,'unconditional')
