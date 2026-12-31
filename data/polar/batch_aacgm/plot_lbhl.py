"""Render observed AACGM-v2 bins on the polar dial, without filling missing cells."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

CM=LinearSegmentedColormap.from_list('aurora',[
    (0,'#000000'),(.035,'#000010'),(.105,'#00008c'),(.18,'#003eff'),
    (.27,'#00d5ff'),(.365,'#86ff87'),(.47,'#fff520'),(.60,'#ff7c00'),
    (.75,'#ff0700'),(1,'#990006')],N=1024)
CM.set_bad('black')
DEFAULT=Path('G:/polar/processed_aacgm/polar_lbhl_aacgm_N_19970110_80x96.npz')

def render(flux,lat_edges,mlt_edges,midpoint,exposure,hemi,path):
    # MLT 00 points down, 06 right, 12 up, 18 left. Use true angular cell edges.
    fig=plt.figure(figsize=(6.4,7.48),facecolor='white')
    ax=fig.add_axes([.107,.185,.786,.6725],projection='polar',facecolor='black')
    ax.set_theta_zero_location('S')
    ax.set_theta_direction(1)
    ax.set_ylim(0,40)
    ax.grid(False)
    mesh=ax.pcolormesh(mlt_edges*np.pi/12,90-np.abs(lat_edges[::-1]),
                       np.ma.masked_invalid(flux[::-1]),shading='flat',antialiased=False,
                       edgecolors='none',cmap=CM,vmin=0,vmax=23)
    ax.set_xticks(np.arange(24)*np.pi/12)
    ax.set_xticklabels([str(h) if h%6==0 else '' for h in range(24)],fontsize=11)
    ax.tick_params(axis='x',pad=4)
    ax.set_yticks(np.arange(5,41,5))
    ax.set_yticklabels([])
    ax.grid(color='#d1d7e0',alpha=.45,linewidth=.48)
    ax.spines['polar'].set_linewidth(.5)
    for r in (10,20,30,39.2):
        label=(90-r) if r<39 else 50
        ax.text(np.deg2rad(158),r,f'{int(label)}°',ha='center',va='bottom' if r<39 else 'top',
                color='#f0f0f0',fontsize=8,bbox=dict(facecolor='black',edgecolor='none',alpha=.6,pad=.4))
    date,clock=np.datetime_as_string(midpoint,unit='ms').split('T')
    clock=clock.rstrip('0').rstrip('.')
    fig.text(.5,.958,'Polar / UVI     LBHL',ha='center',weight='bold',fontsize=17)
    fig.text(.5,.919,f'{date}    {clock} UT     •     {exposure:.1f} s     •     AACGM-v2 {hemi}',
             ha='center',fontsize=10,color='#35435a')
    cb=fig.colorbar(mesh,cax=fig.add_axes([.14,.090,.72,.020]),orientation='horizontal',
                    ticks=[0,2,4,6,8,10,12,14,16,18,20,23],extend='max' if np.nanmax(flux)>23 else 'neither')
    cb.ax.tick_params(labelsize=9,length=3)
    cb.outline.set_visible(False)
    cb.set_label('Estimated electron energy flux  (mW m$^{-2}$)',fontsize=10,labelpad=6)
    fig.savefig(path,dpi=200)
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path',type=Path,nargs='?',default=DEFAULT)
    ap.add_argument('--time',default='20:16:00',help='UT hh:mm:ss on the source date')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    with np.load(args.path,allow_pickle=False) as z:
        if z['schema'].item()!='polar-lbhl-aacgm-v2-80x96':
            raise ValueError('Expected the 80x96 AACGM daily file')
        day=z['source_date'].item()
        target=np.datetime64(f'{day[:4]}-{day[4:6]}-{day[6:]}T{args.time}','ms')
        start=z['start_utc']
        duration=z['exposure_s']
        mid=z['time_utc']
        usable=(z['coverage']>0)&~np.isnat(mid)
        if not usable.any():
            raise ValueError('No observations in this file')
        idx=np.flatnonzero(usable)
        inside=(start[idx]<=target)&((target-start[idx])/np.timedelta64(1,'ms')<np.rint(duration[idx]*1000))
        if inside.any():
            idx=idx[inside]
        i=idx[np.argmin(abs(mid[idx]-target))]
        flux=np.where(z['valid_mask'][i],z['energy_flux'][i],np.nan)
        print('record',z['record'][i], 'start',start[i],'midpoint',mid[i],'quality',z['quality'][i])
        print('observed cells',np.isfinite(flux).sum(),'peak',np.nanmax(flux))
        name=args.path.stem+'_'+np.datetime_as_string(mid[i],unit='s').split('T')[1].replace(':','')+'UT.png'
        output=args.out or args.path.with_name(name)
        render(flux,z['mlat_edges'].astype(float),z['mlt_edges'].astype(float),mid[i],
               duration[i],z['hemisphere'].item(),output)
        print(output)

if __name__=='__main__':
    main()

