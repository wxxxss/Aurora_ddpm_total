"""Independent Python reconstruction of the 1997-01-10 LBHL exposure covering 20:16 UT.
Input is NASA CDF plus calibration tables in the original STUDIO archive. No IDL output required.
"""
import re
from pathlib import Path
import numpy as np
from numpy import sin, cos, tan, arctan2, sqrt
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline
from scipy.io import readsav
from cdflib import CDF, cdfepoch
from run_idl import STUDIO, DATA, OUT, prepare

F = np.float32
D = float(F(np.pi / 180))
R = float(F(180 / np.pi))
CONVERSION = F(30.166) / F(110)
DAY = np.datetime64("1997-01-10")

def seconds(cdf, key="Epoch"):
    times = cdfepoch.to_datetime(cdf.varget(key)).astype('datetime64[s]')
    return (times-DAY).astype('timedelta64[s]').astype(int)

def hours(s):
    return (F(s//3600) + F(s%3600//60)/F(60) + F(s%60)/F(3600))

def read_inputs():
    c = CDF(DATA/'IMG/po_level1_uvi_19970110_v01.cdf')
    filt, rate = (c.varget(k) for k in ('FILTER','FRAMERATE'))
    offsets = np.select([rate==1,rate==2,rate==4],[46,55,73],default=0)
    start = seconds(c,'EPOCH') - offsets
    t0 = 20*3600+16*60
    rec, = np.flatnonzero((filt==4)&(start<=t0)&(t0<start+9.2*rate))
    rec = int(rec)
    read = lambda k: c.varget(k,startrec=rec,endrec=rec)[0]
    meta = {k:int(read(k)) for k in 'SYSTEM GAIN FILTER FRAMERATE DOORPOS TBLNUM SUSPECT'.split()}
    if rec!=1983 or meta!=dict(SYSTEM=1,GAIN=13,FILTER=4,FRAMERATE=2,DOORPOS=2,TBLNUM=0,SUSPECT=0):
        raise ValueError(f'Unexpected frame or instrument state: {rec} {meta}')
    raw = read('INT_IMAGE').astype(np.int16)
    sec = int(start[rec])
    ut = hours(sec)
    def interp(cdf, vectors):
        t = hours(seconds(cdf))
        j = np.searchsorted(t,ut)-1
        return F(vectors[j]+(vectors[j+1]-vectors[j])*(ut-t[j])/(t[j+1]-t[j]))
    orb = CDF(DATA/'ORB/po_or_def_19970110_v01.cdf')
    o = interp(orb,orb.varget('GCI_POS'))
    att = CDF(DATA/'ATT/po_at_def_19970110_v01.cdf')
    ra,dec = (att.varget(k) for k in ('GCI_R_ASCENSION','GCI_DECLINATION'))
    a = interp(att,np.column_stack((F(cos(dec.astype(float)))*F(cos(ra.astype(float))),
                                     F(cos(dec.astype(float)))*F(sin(ra.astype(float))),
                                     F(sin(dec.astype(float))))))
    dsp = CDF(DATA/'DSP/po_pa_def_19970110_v05.cdf')
    t = hours(seconds(dsp))
    angle = dsp.varget('DSP_ANGLE')/F(D)
    # Exposure-averaged piecewise linear interpolation (interp_angles.pro).
    stop = ut+F(9.2)*F(rate[rec])/F(3600)
    knots = np.r_[ut,t[(t>ut)&(t<stop)],stop]
    vals = np.interp(knots,t,angle).astype('f')
    pitch = F(np.sum(np.diff(knots)*(vals[:-1]+vals[1:]))/(2*(stop-ut)))
    slews = np.loadtxt(STUDIO/'platform_slews.list',skiprows=2)
    idx = (slews[:,0]==1997)&(slews[:,1]==10)&(slews[:,2:5]@[3600,60,1]<=sec)
    planned = slews[idx][-1,5]
    if abs(pitch-planned)>0.2:
        raise ValueError("Pitch disagrees with platform slew list")
    return raw, sec, o, a, pitch, meta

def calibrate(raw,meta):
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
        sigma = np.std(diff[mask==1],ddof=1,dtype=np.float64)
        mask[diff>limit*sigma] = 2
        limit *= .95
    im[mask==2] = smoothed[mask==2]
    # Secondary detector, LBHL, gain 13, door open. Source: init_calib + load_files.
    flat = readsav(STUDIO/'ffd_sec.sav').ffd_sec.astype('f')
    return F(4/meta['FRAMERATE'])*F(.53477)*flat*im,mask==2,flat

def orientation(sec):
    """STUDIO ic_gci_transf.pro. Read the 106 nutation terms as data, never execute IDL."""
    source = (STUDIO/'ic_gci_transf.pro').read_text('latin1')
    coeff = {k:np.zeros((n,106)) for k,n in [('ifunar',5),('isinco',2),('icosco',2)]}
    for name,row,start,end,data in re.findall(r'(ifunar|isinco|icosco)\((\d),(\d+):(\d+)\)\s*=\s*\[([^\]]+)\]',source):
        coeff[name][int(row),int(start):int(end)+1] = np.fromstring(data.replace('$',''),dtype='f',sep=',')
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
    t0 = (365*97+96//4+10-.5-36525)/36525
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

def geometry(sec,o,a,pitch):
    # Clockwise rotations, secondary camera offsets and angular pixel sizes.
    def rotate(v,axis,angle):
        h = angle/F(57.2958)
        return v*cos(h)-np.cross(axis,v)*sin(h)+axis*(axis@v)*(1.-cos(h))
    v = np.cross(np.cross(o,a).astype(float),a)
    v = rotate(v,a,pitch)
    y = unit(np.cross(a,v))
    v = rotate(v,y,41.6*.03511)
    v = rotate(v,y,-5.3*.03511)
    x = unit(rotate(v,a,2.*.03511))
    y = unit(np.cross(a,x))
    z = np.cross(x,y)
    row,col = np.indices((228,200))
    rays = unit(x+(col[...,None]-99.5)*tan(.04178*D)*y+(row[...,None]-113.5)*tan(.03511*D)*z)
    # Near intersection with the oblate 120 km emission shell, ptg.pro.
    re = 6378.136+120
    rp = 6378.136*(1-1/298.257)+120
    w = np.array([1.,1.,(re/rp)**2])
    aa = (rays*rays)@w
    bb = rays@(o*w)
    cc = float(o[0]*o[0]+o[1]*o[1])+float(o[2]*o[2])*w[2]-re*re
    disc = bb**2-aa*cc
    dist = (-bb-sqrt(np.maximum(0,disc)))/aa
    rot = orientation(sec)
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
    return lat,lon,F(inv),rot,x

def background(sec,lat,lon):
    # Original floating-point greg_to_jdaynum and ephem used for SZA in STUDIO.
    y,m,d = F(1997),F(1),F(10)
    u = hours(sec)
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

def magnetic(sec,lat,lon):
    apex = np.fromfile(STUDIO/'apexarry.sav',dtype='>f4').reshape(2,181,361).astype('f')
    def interp(table):
        return ndi.map_coordinates(table,[lat+90,lon%360],order=1,mode='nearest')
    mlat = interp(apex[0])
    mlon = arctan2(interp(sin(apex[1]*D)),interp(cos(apex[1]*D)))/F(D)
    # subsol.pro for year 1997, day 10, followed by geo2mag.pro.
    yr,nleap = -3,0
    df = sec/86400-1.5+10
    l = -79.549-.238699*(yr-4*nleap)+.0308514*nleap+.9856474*df
    g = (-2.472-.2558905*(yr-4*nleap)-.0379617*nleap+.9856003*df)*D
    lm = (l+1.915*sin(g)+.020*sin(2*g))*D
    eps = (23.439-4e-7*(df+365*yr+nleap))*D
    alpha = arctan2(cos(eps)*sin(lm),cos(lm))*R
    delta = np.arcsin(sin(eps)*sin(lm))*R
    ss_lon = 180-sec/240-l+alpha
    p,u,v = 10.66*D,(90-delta)*D,(ss_lon+71.5)*D
    colat = np.arccos(cos(p)*cos(u)+sin(p)*sin(u)*cos(v))
    b = np.arcsin(sin(u)*sin(v)/sin(colat))/D
    if u>arctan2(tan(p),cos(v)):
        b = 180-b
    ss_mlon = 360-(b+180)%360
    mlt = ((mlon-F(ss_mlon))/15+12+48)%24
    for z in (mlat,mlon,mlt):
        z[~np.isfinite(lat)] = np.nan
    return mlat,mlon,mlt

def project(image,mlat,mlt,valid):
    """geo2mlt: 0.5 degree Cartesian bins, then one-pass fill of adjacent empty bins."""
    ok = valid & (mlat>60) & np.isfinite(image)
    r = 90-mlat[ok].astype(float)
    h = mlt[ok].astype(float)*15*D
    ix = np.clip(np.floor(60.5+2*r*sin(h)).astype(int),0,119)
    iy = np.clip(np.floor(60.5-2*r*cos(h)).astype(int),0,119)
    n = np.zeros((120,120),np.int32)
    total = np.zeros_like(n,dtype='f')
    np.add.at(n,(iy,ix),1)
    np.add.at(total,(iy,ix),image[ok])
    q = np.maximum(total/np.maximum(1,n).astype('f'),0)
    row,col = np.indices(n.shape)
    alat = 90-np.hypot(row-60,col-60)*.5
    amlt = (np.rad2deg(arctan2(col-60.,60.-row))/15)%24
    box = np.ones((3,3))
    count = ndi.convolve((n>0).astype(int),box,mode='constant')
    fill = (n==0)&(count>0)&(alat>=60)
    q[fill] = ndi.convolve(q,box,mode='constant')[fill]/count[fill]
    return q*CONVERSION,n,fill,alat,amlt

def run():
    prepare()
    raw,sec,o,a,pitch,meta = read_inputs()
    cal,bad,flat = calibrate(raw,meta)
    lat,lon,inv,rot,x = geometry(sec,o,a,pitch)
    day,sza = background(sec,lat,lon)
    mlat,mlon,mlt = magnetic(sec,lat,lon)
    image = cal*inv-day
    flux,n,fill,alat,amlt = project(image,mlat,mlt,inv>0)
    result = dict(raw_img=raw,cal=cal,cleaned=bad,flat=flat,lat=lat,lon=lon,inv_saved=inv,
                  dayglo=day,sza=sza,lat_mag=mlat,lon_mag=mlon,mlt=mlt,image=image,flux=flux,
                  counts=n,filled=fill,alat=alat,amlt=amlt,rotm=rot,l0=x,angle=pitch,
                  ut=hours(sec),o_gci=o,a_gci=a,record=1983)
    np.savez_compressed(OUT/'python.npz',**result)
    print('Python:',meta,'start UT (seconds)',sec,'flux max',np.max(flux))
    return result

if __name__=='__main__':
    from plot_uvi import save_single
    save_single(run(),'Python','Python')

