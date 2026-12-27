"""Orthographic polar-cap comparison on Blue Marble with a solar terminator and AACGM-v2."""
from art import *
from PIL import Image
import aacgmv2,sys
from functools import lru_cache

night='#03070c'
green=colors.LinearSegmentedColormap.from_list('oval',['#00230b','#005110','#00860b','#27c911','#b7fa11','#ffef00','#ff9c00','#ff4109','#ff170c'],512)
N=1050
@lru_cache(maxsize=1)
def planet():
    im=np.array(Image.open(D/'background_img/BlueMarble_NextGeneration_plate_carree_6k.jpg').convert('RGB'))
    z=np.linspace(-1,1,N,dtype='f')
    X,Y=np.meshgrid(z,-z)
    rr=X*X+Y*Y
    Z=np.sqrt(np.maximum(1-rr,0))
    a=np.deg2rad(84)
    la=np.arcsin((Z*np.sin(a)+Y*np.cos(a)).clip(-1,1))
    lo=(np.arctan2(X,Z*np.cos(a)-Y*np.sin(a))+np.deg2rad(-93)+np.pi)%(2*np.pi)-np.pi
    ij=[(0.5-la/np.pi)*(im.shape[0]-1),(.5+lo/(2*np.pi))*(im.shape[1]-1)]
    base=np.stack([nd.map_coordinates(im[:,:,i],ij,order=1,mode='nearest') for i in range(3)],axis=-1).astype('f')/255
    return la,lo,rr,Z,base
def globe(t):
    la,lo,rr,Z,base=planet()
    th=2*np.pi*(t.timetuple().tm_yday-1+(t.hour-12)/24)/365
    decl=.006918-.399912*np.cos(th)+.070257*np.sin(th)-.006758*np.cos(2*th)+.000907*np.sin(2*th)-.002697*np.cos(3*th)+.00148*np.sin(3*th)
    eq=229.18*(.000075+.001868*np.cos(th)-.032077*np.sin(th)-.014615*np.cos(2*th)-.040849*np.sin(2*th))
    angle=lo+np.pi*((t.hour+t.minute/60+t.second/3600+eq/60)/12-1)
    mu=np.sin(decl)*np.sin(la)+np.cos(decl)*np.cos(la)*np.cos(angle)
    sun=(.5+.5*np.tanh(mu/.024))[:,:,None]
    ocean=np.array([.49,.77,.98],dtype='f')
    bg=(.57*base+.43*ocean)
    bg=(bg*.74+np.array([.03,.07,.105]))*(1-sun)+np.minimum(1,bg*1.08+.115)*sun
    bg=bg*(1-.22*rr[:,:,None])+.23*(1-Z[:,:,None])**2*ocean
    line=np.minimum(abs((np.rad2deg(la)+5)%10-5),abs((np.rad2deg(lo)+15)%30-15)*np.cos(la))
    bg+=(1-bg)*.155*np.exp(-(line/.075)**2)[:,:,None]
    # Interpolate the magnetic Cartesian coordinates to avoid a false seam at midnight.
    phi=np.linspace(30,90,181); lam=np.linspace(-180,180,541)
    aa,bb=np.meshgrid(phi,lam,indexing='ij')
    ml,mlo,_=aacgmv2.convert_latlon_arr(aa.ravel(),bb.ravel(),np.full(aa.size,120.),t,method_code='G2A')
    ang=(mlo/15+float(aacgmv2.convert_mlt(0,t)[0]))*np.pi/12
    def mapto(f):
        return nd.map_coordinates(f.reshape(aa.shape),[(np.rad2deg(la)-30)*3,(np.rad2deg(lo)+180)*1.5],order=1,mode='nearest')
    X=mapto((90-ml)*np.cos(ang));Y=mapto((90-ml)*np.sin(ang))
    i=(40-np.hypot(X,Y))*79/40
    i=np.where((la>np.pi/6)&np.isfinite(i),i,-10)
    j=np.nan_to_num(np.arctan2(Y,X)*48/np.pi)%96
    return bg.astype('f'),i,j,rr
def draw(ax,params,y,norm,outline=None):
    bg,i,j,rr=params
    v,valid=periodic(y,i,j)
    alpha=(np.clip((v-.055)/.18,0,1)*valid)[:,:,None]
    pix=bg*(1-alpha)+green(norm(v))[:,:,:3]*alpha
    pix[rr>1]=colors.to_rgb(night)
    ax.imshow(np.clip(pix,0,1),interpolation='antialiased')
    if outline is not None:
        # Trace the boundary of the complete model-filled mask, including the 50° edge.
        _,m=periodic(np.where(outline,1.,np.nan),i,j)
        ax.contour(m.astype(float),levels=[.5],colors=['#ff3835'],linewidths=1.08,antialiased=True)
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
        draw(panel(f,x,.185,w,w*9.4/6.15),params,y,norm)
    label(f,.5,.158,rowtag(r),10,False,'#c9dbe8')
    scale(f,[.226,.104,.548,.018],green,norm,[0,1,4,9,16,25,28],'Electron energy flux  ('+unit+')','white','max')
    save(f,F/'data_image'/k)
def recon(k):
    rows,u=inputs(k);rec=predictions(k)[0]['observed']
    figs=[plt.figure(figsize=(12,10.48),facecolor=night) for _ in range(2)]
    norm=colors.PowerNorm(.78,0,9)
    for n in range(2):
        ix=n+1;r=rows[ix];params=globe(utc(r['t']))
        for version,f in enumerate(figs):
            line=.899-.407*n
            label(f,.5,line,('Quiet' if n==0 else 'Strong')+r'   ·   $V_{\mathrm{sw}}$ = '+str(round(r['wind'][3]))+r' km s$^{-1}$   ·   '+rowtag(r),11,False,'#d8e7f0')
            for j,y in enumerate([u['truth'][ix],rec[ix],u['ref'][ix]]):
                x=.017+j*.33;w=.306
                if not n:label(f,x+w/2,.963,[names[k],'Conditional DDPM','OVATION Prime'][j],14,True,'white')
                draw(panel(f,x,line-.379,w,w*12/10.48),params,y,norm,~u['known'][ix] if version and j==1 else None)
    for v,f in enumerate(figs):
        scale(f,[.292,.066,.416,.012],green,norm,[0,1,2,3,5,7,9],'Electron energy flux  ('+unit+')','white','max')
        save(f,result/'reconstruction'/(k+('_outline' if v else '')))
if __name__=='__main__':
    for k in names:
        if 'data' in sys.argv:data(k)
        if 'recon' in sys.argv:recon(k)
