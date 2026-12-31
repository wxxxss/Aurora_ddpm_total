"""Batch Polar/UVI LBHL over NASA daily files. Only AACGM-v2, no IDL needed."""
from pathlib import Path
from datetime import date, datetime, timedelta
import argparse
import json
import re
import sys
from collections import Counter
import numpy as np
import aacgmv2
import cdflib
from cdflib import CDF, cdfepoch
from uvi_core import F, D, GAIN_COEFF, flat_field, clean, geometry, background

ROOT = Path('G:/polar')
FLAGS = {1:'suspect',2:'platform_unlocked',4:'unsupported_mode_or_gain',
         8:'power_off_or_unknown_door',16:'aux_gap_or_invalid',
         32:'no_direct_cap_sample',64:'aux_endpoint_extrapolation',
         128:'slew_list_angle_substituted',256:'some_invalid_AACGM',512:'missing_metadata'}
LAT_EDGES = np.arange(50.,90.5,.5)
MLT_EDGES = np.arange(0.,24.25,.25)
MLAT = (LAT_EDGES[1:] + LAT_EDGES[:-1])/2
MLT = (MLT_EDGES[1:] + MLT_EDGES[:-1])/2
SHAPE = (len(MLAT),len(MLT))
DOMAIN = np.ones(SHAPE, dtype=bool)
METRICS = ('lbhl_R','energy_flux','sza_deg','view_zenith_deg','dayglow_R')
SCHEMA='polar-lbhl-aacgm-v2-80x96'

def catalog(folder,prefix):
    matches={}
    for f in folder.rglob(prefix+'*.cdf'):
        m=re.fullmatch(re.escape(prefix)+r'(\d{8})_v(\d+)\.cdf',f.name)
        if m:
            day,version=m[1],int(m[2])
            if day not in matches or version>matches[day][0]:
                matches[day]=(version,f)
    return {d:v[1] for d,v in matches.items()}

def clock(c,key='Epoch'):
    return np.asarray(cdfepoch.to_datetime(c.varget(key))).reshape(-1).astype('datetime64[ms]')

def hours(t):
    return F(t//3600)+F(t%3600//60)/F(60)+F(t%60)/F(3600)

def aux_table(files,day,kind):
    tables=[]
    for path in files:
        c=CDF(path)
        sec=(clock(c)-np.datetime64(day)).astype('timedelta64[s]').astype('i8')
        if kind=='ORB':
            v=c.varget('GCI_POS')
            good=(np.linalg.norm(v,axis=1)>6371)&(np.linalg.norm(v,axis=1)<1e5)
        elif kind=='ATT':
            ra,dec=(c.varget(k).astype(float) for k in ('GCI_R_ASCENSION','GCI_DECLINATION'))
            v=np.column_stack([F(np.cos(dec))*F(np.cos(ra)),F(np.cos(dec))*F(np.sin(ra)),F(np.sin(dec))])
            good=(abs(ra)<=2*np.pi+.001)&(abs(dec)<=np.pi/2+.001)
        else:
            v=c.varget('DSP_ANGLE')/F(D)
            good=abs(v)<=180
        tables.append((sec[good],v[good]))
    t,v=(np.concatenate(arr) for arr in zip(*tables))
    t,idx=np.unique(t,return_index=True)
    if len(t)<2:
        raise ValueError('Too few valid records in '+kind)
    return t,hours(t),v[idx]

def vector(table,sec,cadence):
    t,h,v=table
    j=int(np.clip(np.searchsorted(t,sec,side='right')-1,0,len(t)-2))
    if sec<t[0]-cadence or sec>t[-1]+cadence or t[j+1]-t[j]>2*cadence:
        raise ValueError('Auxiliary data gap')
    return F(v[j]+(v[j+1]-v[j])*(hours(sec)-h[j])/(h[j+1]-h[j])),bool(sec<t[0] or sec>t[-1])

def pointing(table,sec,duration,slews):
    t,h,angle=table
    stop=sec+duration
    lo=np.searchsorted(t,sec,side='right')-1
    hi=np.searchsorted(t,stop)
    if lo<0 or hi>=len(t) or np.max(np.diff(t[lo:hi+1]))>180:
        raise ValueError('Unbracketed DSP')
    x=np.r_[hours(sec),h[lo+1:hi],hours(sec)+F(duration)/F(3600)]
    y=F(np.interp(x,h,angle))
    pitch=F(np.sum(np.diff(x)*(y[:-1]+y[1:]))/(2*(x[-1]-x[0])))
    flag=0
    if slews is not None:
        j=np.searchsorted(slews[:,0],sec,side='right')-1
        if j>=0 and abs(pitch-slews[j,1])>.2:
            pitch=F(slews[j,1])
            flag=128
    return pitch,flag

def active_bins(mlat,mlt):
    """Flatten [absolute magnetic latitude, magnetic local time] for valid pixels."""
    row = np.minimum(np.floor((mlat-50.)*2).astype(int),len(MLAT)-1)
    col = np.floor((mlt%24.)*4).astype(int)%len(MLT)
    return row*len(MLT)+col

def grid(p,idx,raw,sec,day,o,a,pitch,studio,sign):
    system,gain,door,rate,table,nfrm=(int(p[k][idx]) for k in
        ('system','gain','doorpos','framerate','tblnum','nfrm'))
    lat,lon,inv,vza=geometry(sec,o,a,pitch,day,system,studio)
    flat=flat_field(studio,system)
    # This latitude prefilter only removes the opposite hemisphere at low altitude.
    use=(inv>0)&(raw>1)&(flat>0)&np.isfinite(lat+lon)&(lat*sign>0)
    if not use.any():
        return 32
    glat=lat[use]
    glon=(lon[use]+180)%360-180
    stamp=datetime.combine(day,datetime.min.time())+timedelta(seconds=int(sec))
    ml,mlon,_=aacgmv2.convert_latlon_arr(glat,glon,np.full(glat.size,120.),stamp)
    # At one UT, magnetic longitude to MLT is a single longitude rotation.
    zero=float(aacgmv2.convert_mlt(0.,stamp)[0])
    mt=(mlon/15.+zero)%24
    good=np.isfinite(ml+mt)
    flags=0 if good.all() else 256
    keep=good&(ml*sign>=50)&(ml*sign<=90)
    if not keep.any():
        return flags|32
    take=np.flatnonzero(use)[keep]
    bins=active_bins(ml[keep]*sign,mt[keep]%24)
    pedestal=55 if table and nfrm==2 else 28
    ip=36.7/(1.5*nfrm) if table else 4./rate
    im,cleaned=clean(raw,pedestal)
    gain_scale=F(ip)*GAIN_COEFF[system,gain-1]/F(.54 if door==3 else 1.)
    signal=(gain_scale*flat.ravel()[take]*im.ravel()[take])*inv.ravel()[take]
    bg,sza=background(sec,lat.ravel()[take],lon.ravel()[take],day)
    n=np.bincount(bins,minlength=DOMAIN.size)
    occupied=n>0
    def mean(key,values):
        total=np.bincount(bins,weights=values,minlength=n.size)
        p[key][idx].flat[occupied]=(total[occupied]/n[occupied]).astype('f')
    mean('lbhl_R',(signal-bg)*30.166)
    mean('dayglow_R',bg*30.166)
    mean('sza_deg',sza)
    mean('view_zenith_deg',vza.ravel()[take])
    p['energy_flux'][idx]=np.maximum(p['lbhl_R'][idx],0)/110
    p['n_obs'][idx].flat[:]=n
    p['n_cleaned'][idx].flat[:]=np.bincount(bins[cleaned.ravel()[take]],minlength=n.size)
    p['coverage'][idx]=occupied.sum()/DOMAIN.sum()
    return flags

def process(paths,day,studio,dest,sign,force,slews):
    daystr=day.strftime('%Y%m%d')
    hemi='N' if sign>0 else 'S'
    output=dest/f'polar_lbhl_aacgm_{hemi}_{daystr}_80x96.npz'
    if output.exists() and not force:
        with np.load(output,allow_pickle=False) as z:
            if z['schema'].item()!=SCHEMA or list(z['source_files'])!=[f.name for f in paths.values()]:
                raise ValueError('Source list or schema changed. Review before using --force')
        print('Exists:',output)
        return
    c=CDF(paths['IMG'])
    names={s.strip() for s in c.cdf_info().rVariables+c.cdf_info().zVariables}
    rec=np.flatnonzero(c.varget('FILTER')==4).astype('i4')
    n=len(rec)
    print(daystr,hemi,n,'LBHL records',flush=True)
    epoch=clock(c,'EPOCH')[rec]
    shape=(n,*SHAPE)
    p={key:np.full(shape,np.nan,'f4') for key in METRICS}
    p.update(n_obs=np.zeros(shape,'u2'),n_cleaned=np.zeros(shape,'u2'),record=rec,
             epoch_utc=epoch,quality=np.zeros(n,'u2'),coverage=np.zeros(n,'f4'),
             dsp_deg=np.full(n,np.nan,'f4'),orbit_gci_km=np.full((n,3),np.nan,'f8'),
             spin_axis_gci=np.full((n,3),np.nan,'f4'))
    missing=[]
    for key in 'FRAMERATE TBLNUM NFRM SYSTEM GAIN DOORPOS SUSPECT PFLCK HVPSEN'.split():
        if key not in names:
            if key not in ('TBLNUM','NFRM','SUSPECT','PFLCK','HVPSEN'):
                raise ValueError('Missing CDF variable '+key)
            missing.append(key)
            p[key.lower()]=np.full(n,0 if key in ('TBLNUM','NFRM') else -1,'i8')
        else:
            p[key.lower()]=c.varget(key)[rec].astype('i8')
    if missing:
        p['quality'][:]|=512
    rate=p['framerate']
    ofs=np.select([rate==1,rate==2,rate==4],[46,55,73],default=-1)
    dur=np.where(p['tblnum']==0,rate*9200,p['nfrm']*1500)
    bad=(ofs<0)|((p['tblnum']!=0)&~np.isin(p['nfrm'],[1,2]))
    start=epoch.astype('datetime64[s]')-ofs.astype('timedelta64[s]')
    start[bad]=np.datetime64('NaT')
    p.update(start_utc=start.astype('datetime64[ms]'),time_utc=start+(dur//2).astype('timedelta64[ms]'),
             exposure_s=np.where(bad,np.nan,dur/1000).astype('f4'))
    p['quality'][p['suspect']>0]|=1
    p['quality'][p['pflck']>0]|=2
    p['quality'][bad|~np.isin(p['system'],[0,1])|(p['gain']<2)|(p['gain']>15)]|=4
    p['quality'][(p['hvpsen']==0)|~np.isin(p['doorpos'],[1,2,3])]|=8
    orb=aux_table([paths['ORB']],day,'ORB')
    att=aux_table([paths['ATT']],day,'ATT')
    dsp=aux_table([v for k,v in paths.items() if k.startswith('DSP')],day,'DSP')
    today=slews[(slews[:,0]==day.year)&(slews[:,1]==day.timetuple().tm_yday)]
    commands=np.column_stack((today[:,2:5]@[3600,60,1],today[:,5])) if len(today) else None
    # Read nearby CDF records together, bounding RAM even with long observations.
    for pos in range(0,n,24):
        ids=rec[pos:pos+24]
        block=None
        if int(ids[-1]-ids[0])<=160:
            block=c.varget('INT_IMAGE',startrec=int(ids[0]),endrec=int(ids[-1]))
        for i in range(pos,pos+len(ids)):
            if p['quality'][i]&15:
                continue
            sec=int((start[i]-np.datetime64(day))/np.timedelta64(1,'s'))
            try:
                o,eo=vector(orb,sec,60)
                a,ea=vector(att,sec,600)
                pitch,flag=pointing(dsp,sec,dur[i]/1000,commands)
            except ValueError:
                p['quality'][i]|=16
                continue
            p['quality'][i]|=flag|(64 if eo or ea else 0)
            p['dsp_deg'][i]=pitch
            p['orbit_gci_km'][i]=o
            p['spin_axis_gci'][i]=a
            j=int(rec[i])
            image=block[j-ids[0]] if block is not None else c.varget('INT_IMAGE',startrec=j,endrec=j)[0]
            if image.shape!=(228,200):
                raise ValueError(f'Unexpected INT_IMAGE dimensions: {image.shape}')
            stamp=day+timedelta(days=sec//86400)
            p['quality'][i]|=grid(p,i,image,sec%86400,stamp,o,a,pitch,studio,sign)
        if pos%120==0:
            print(min(pos+len(ids),n),'/',n,flush=True)
    p.update(valid_mask=p['n_obs']>0,mlat=F(MLAT*sign),mlt=F(MLT),domain=DOMAIN,
             mlat_edges=F(LAT_EDGES*sign),mlt_edges=F(MLT_EDGES),
             source_files=np.array([f.name for f in paths.values()]),source_date=daystr,
             schema=SCHEMA,hemisphere=hemi,band='LBHL',coordinate='AACGM-v2',height_km=120.,
             aacgm_version=aacgmv2.__version__,cdflib_version=cdflib.__version__,
             quality_bits_json=json.dumps(FLAGS),flux_unit='mW/m^2',R_per_mW_m2=110.,
             config_json=json.dumps(dict(dayglow_amp=76.,dayglow_phi=.83,los_limit_deg=78,
                 coord_time='start_utc',mlat_step_deg=.5,mlt_step_hours=.25,
                 axes=['time','mlat','mlt'],photon_to_R=30.166,missing_fields=missing,
                 cell_rule='direct pixel mean, no fill',kernel='STUDIO 6.4 LBHL')))
    temp=output.with_suffix('.npz.part')
    with temp.open('wb') as f:
        np.savez_compressed(f,**p)
    temp.replace(output)
    print(output,'nonempty',int((p['coverage']>0).sum()),'quality',Counter(p['quality'].tolist()),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw',type=Path,default=ROOT/'raw_data')
    ap.add_argument('--studio',type=Path,default=ROOT/'lbhl_19970110'/'studio')
    ap.add_argument('--out',type=Path,default=ROOT/'processed_aacgm')
    ap.add_argument('--start',type=date.fromisoformat,default=date.min)
    ap.add_argument('--end',type=date.fromisoformat,default=date.max)
    ap.add_argument('--hemisphere',choices=['N','S','both'],default='N')
    ap.add_argument('--force',action='store_true',help='Replace existing daily products after successful processing')
    args=ap.parse_args()
    catalogs={k:catalog(args.raw/k,v) for k,v in dict(IMG='po_level1_uvi_',ORB='po_or_def_',ATT='po_at_def_',DSP='po_pa_def_').items()}
    days=[datetime.strptime(d,'%Y%m%d').date() for d in sorted(catalogs['IMG'])]
    days=[d for d in days if args.start<=d<=args.end]
    if not days:
        ap.error('No matching UVI CDF files')
    args.out.mkdir(parents=True,exist_ok=True)
    slews=np.loadtxt(args.studio/'platform_slews.list',skiprows=2)
    failures=[]
    for day in days:
        try:
            paths={k:lookup[day.strftime('%Y%m%d')] for k,lookup in catalogs.items()}
            prev=(day-timedelta(days=1)).strftime('%Y%m%d')
            if prev in catalogs['DSP']:
                paths['DSP_prev']=catalogs['DSP'][prev]
            for sign in ([1,-1] if args.hemisphere=='both' else [1 if args.hemisphere=='N' else -1]):
                process(paths,day,args.studio,args.out,sign,args.force,slews)
        except Exception as exc:
            failures.append(str(day))
            print(day,'failed:',repr(exc),file=sys.stderr,flush=True)
    if failures:
        raise SystemExit('Check input files / auxiliary coverage for: '+', '.join(failures))

if __name__=='__main__':
    main()

