"""Polar UVI LBHL. STUDIO 6.4 calibration, geometry, solar and LOS models.
Adapted from https://doi.org/10.6084/m9.figshare.5197084
"""
from functools import lru_cache
import re
import numpy as np
from numpy import sin, cos, tan, arctan2, sqrt
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline
from scipy.io import readsav

F = np.float32
D = float(F(np.pi/180))
R = float(F(180/np.pi))

# LBHL column in studio.pro:init_calib, indexed by SYSTEM and GAIN-1.
GAIN_COEFF = np.array([
    [0,19339.2,5936.71,2079.79,609.391,336.482,83.7727,34.9614,16.3236,6.40639,2.96296,1.41804,.29860,.07476,.01669],
    [0,17965.3,8671.45,2568.42,684.695,374.352,121.363,58.2501,27.5540,10.0387,4.87942,2.25800,.53477,.17352,.05056]
],dtype='f')

@lru_cache(None)
def flat_field(studio,system):
    key = ('f13_pri','ffd_sec')[system]
    return readsav(studio/(key+'.sav'))[key].astype('f')

def clean(raw,pedestal):
    # cleen_image.pro: circular parabolic filter and iterative positive-outlier mask.
    r,c = np.mgrid[-5:6,-5:6]
    k = F(np.maximum(0,1-(r*r+c*c)/25))
    k /= k.sum()
    mask = F(raw>1)
    im = F(raw)-28
    limit = 6.
    while limit>=4:
        smoothed = ndi.convolve(mask*im,k,mode='wrap')
        diff = im-smoothed
        if (mask==1).sum()<2: break
        sigma = np.std(diff[mask==1],ddof=1,dtype=np.float64)
        mask[diff>limit*sigma] = 2
        limit *= .95
    im[mask==2] = smoothed[mask==2]
    return im+(28-pedestal),mask==2

@lru_cache(None)
def coefficients(studio):
    source = (studio/'ic_gci_transf.pro').read_text('latin1')
    coeff = {k:np.zeros((n,106)) for k,n in [('ifunar',5),('isinco',2),('icosco',2)]}
    for name,row,start,end,data in re.findall(r'(ifunar|isinco|icosco)\((\d),(\d+):(\d+)\)\s*=\s*\[([^\]]+)\]',source):
        coeff[name][int(row),int(start):int(end)+1] = np.fromstring(data.replace('$',''),dtype='f',sep=',')
    if coeff['isinco'][0,0]!=-171996 or not coeff['ifunar'].any():
        raise ValueError('Missing STUDIO nutation table')
    return coeff

def orientation(sec,date,studio):
    coeff = coefficients(studio)
    def nut(t):
        s = float(F(np.pi))/648000
        arg = s*(F([335778.877,450160.280,1287099.804,485866.733,1072261.307]).astype(float)
                 +(np.array([1342,-5,99,1325,1236])*1296000.+F([295263.137,-482890.539,1292581.224,715922.633,1105601.328]))*t
                 +np.array([-13.257,7.455,-.577,31.310,-6.891])*t*t
                 +np.array([.011,.008,-.012,.064,.019])*t**3)
        phase = arg @ coeff['ifunar']
        eps = (float(F(84381.448))-46.815*t-.00059*t**2+.001813*t**3)*s
        de = ([1,t]@coeff['icosco']@cos(phase))*s*1e-4
        dp = ([1,t]@coeff['isinco']@sin(phase))*s*1e-4
        return eps,de,dp
    f = sec/86400
    t0 = ((date-date.replace(year=2000,month=1,day=1)).days-.5)/36525
    eps,de,dp = nut(t0)
    c0,c1,c2,c3,c4,tau = map(float,F([1.7533685592332653,628.33197068884084,6.7707139449e-6,6.3003880989848915,-4.508767234e-10,2*np.pi]))
    gst = np.fmod(c0+t0*(c1+t0*(c2+c4*t0))+c3*f,tau)%tau + dp*cos(eps+2*de)
    t = t0+f/36525
    eps,de,dp = nut(t)
    zeta = .011180860865024398*t+1.46355554053e-6*t**2+8.72567663e-8*t**3
    theta = .00971717345516967*t-2.06845757045e-6*t**2-2.028121072e-7*t**3
    z = .011180860865024398*t+5.30715840437e-6*t**2+8.825063437e-8*t**3
    def rz(v):
        return np.array([[cos(v),-sin(v),0],[sin(v),cos(v),0],[0,0,1]])
    def rx(v):
        return np.array([[1,0,0],[0,cos(v),-sin(v)],[0,sin(v),cos(v)]])
    pre = rz(z) @ [[cos(theta),0,-sin(theta)],[0,1,0],[sin(theta),0,cos(theta)]] @ rz(zeta)
    nutation = rx(eps+de) @ rz(dp) @ rx(-eps)
    return rz(-gst) @ pre @ nutation

def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True)

def geometry(sec,o,a,pitch,date,system,studio):
    # Clockwise rotations, camera-dependent offsets and angular pixel sizes.
    def rotate(v,axis,angle):
        h = angle/F(57.2958)
        return v*cos(h)-np.cross(axis,v)*sin(h)+axis*(axis@v)*(1.-cos(h))
    v = np.cross(np.cross(o,a).astype(float),a)
    v = rotate(v,a,pitch)
    y = unit(np.cross(a,v))
    offset,pr,pc,sign = ((7.,.03380,.03987,-1),(41.6,.03511,.04178,1))[system]
    v = rotate(v,y,offset*pr)
    v = rotate(v,y,-5.3*pr)
    x = unit(rotate(v,a,2.*pr))
    y = unit(np.cross(a,x))
    z = np.cross(x,y)
    row,col = np.indices((228,200))
    rays = unit(x+(col[...,None]-99.5)*tan(pc*D)*y+(row[...,None]-113.5)*sign*tan(pr*D)*z)
    # Near intersection with the oblate 120 km emission shell, ptg.pro.
    re = 6378.136+120
    rp = 6378.136*(1-1/298.257)+120
    w = np.array([1.,1.,(re/rp)**2])
    aa = (rays*rays)@w
    bb = rays@(o*w)
    cc = float(o[0]*o[0]+o[1]*o[1])+float(o[2]*o[2])*w[2]-re*re
    disc = bb**2-aa*cc
    dist = (-bb-sqrt(np.maximum(0,disc)))/aa
    rot = orientation(sec,date,studio)
    pos = (o+dist[...,None]*rays)@rot.T
    lat = arctan2(pos[...,2]*w[2],np.hypot(pos[...,0],pos[...,1]))/D
    lon = (arctan2(pos[...,1],pos[...,0])/D)%360
    invalid = (disc<=0)|(dist<=0)
    lat[invalid] = lon[invalid] = np.nan
    # Empirical LBHL slant path correction, studio.pro area_los.
    s = unit(rot@o)
    u = np.arcsin(s[2])
    th = np.arccos(np.clip(sin(u)*sin(lat*D)+cos(u)*cos(lat*D)*cos(arctan2(s[1],s[0])-lon*D),-1,1))
    ang = th+arctan2(sin(th),np.linalg.norm(o.astype(float))/6371-cos(th))
    inv = np.zeros_like(lat)
    ok = ang<np.deg2rad(78)
    mu = cos(ang[ok])
    inv[ok] = mu/np.exp(.061*(1-1/mu))
    return lat,lon,F(inv),np.rad2deg(ang)

def background(sec,lat,lon,date):
    # Original floating-point greg_to_jdaynum and ephem used for SZA in STUDIO.
    y,m,d = F(date.year),F(date.month),F(date.day)
    u = F(sec//3600)+F(sec%3600//60)/F(60)+F(sec%60)/F(3600)
    q = (m-14)/12
    jd = F(F(1461*(y+4800+q)/4)+F(367*(m-2-12*q)/12)-F(3*(y+4900+q)/400)+d-32075)
    t = (F(jd+u/24)-2451545.)/36525
    l = np.fmod(280.460+36000.770*t,360)
    g = (357.528+35999.050*t)*D
    lm = (l+1.915*sin(g)+.020*sin(2*g))*D
    ep = (23.4393-.013*t)*D
    gha = 15*u-180-1.915*sin(g)-.020*sin(2*g)+2.466*sin(2*lm)-.053*sin(4*lm)
    dec = np.arcsin(sin(ep)*sin(lm))
    sza = np.arccos(np.clip(sin(dec)*sin(lat*D)+cos(dec)*cos(lat*D)*cos((lon+gha)%360*D),-1,1))*R
    deg = np.arange(151,dtype='f')
    model = 76*cos(.83*deg*F(D))**2
    model[model.argmin():] = 0
    return CubicSpline(deg,model,bc_type='natural')(sza),sza

