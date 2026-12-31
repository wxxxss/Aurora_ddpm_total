"""Check a direct-only daily file; compare the January test event with the single-frame result."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np

def check(path,reference):
    with np.load(path,allow_pickle=False) as p:
        print('NPZ',path.name,round(path.stat().st_size/2**20,2),'MiB')
        rec=p['record']
        n=len(rec)
        flags=p['quality']
        time=p['time_utc']
        print('rows',n,'flags',Counter(flags.tolist()))
        print('first and last midpoint',time[:1],time[-1:])
        print('rows outside nominal date',np.sum((time.astype('datetime64[D]')!=p['epoch_utc'].astype('datetime64[D]'))&~np.isnat(time)))
        assert np.all(np.diff(rec)>0)
        mask=p['valid_mask']
        counts=p['n_obs']
        assert mask.shape==(n,120,120)
        assert np.array_equal(mask,counts>0)
        assert np.all(p['n_cleaned']<=counts)
        assert not mask[:,~p['domain']].any()
        assert not mask[(flags&63)>0].any()
        assert np.allclose(mask.sum((1,2))/p['domain'].sum(),p['coverage'])
        print('nonempty',int((p['coverage']>0).sum()),'strict',int(((p['coverage']>0)&(flags==0)).sum()))
        print('coverage percentiles',np.percentile(p['coverage'],[0,25,50,75,100]) if n else [])
        for key in ['sza_deg','view_zenith_deg','dayglow_R','lbhl_R','energy_flux']:
            grid=p[key]
            assert np.array_equal(np.isfinite(grid),mask), key
            if mask.any():
                print(key,'range',float(np.nanmin(grid)),float(np.nanmax(grid)))
        flux=p['energy_flux']
        assert np.allclose(flux,np.maximum(p['lbhl_R'],0)/110,equal_nan=True)
        if p['source_date'].item()=='19970110' and p['hemisphere'].item()=='N' and reference.exists():
            i,=np.flatnonzero(rec==1983)
            assert time[i]==np.datetime64('1997-01-10T20:16:06.200')
            with np.load(reference,allow_pickle=False) as old:
                overlap=mask[i]&old['direct']
                delta=flux[i][overlap]-old['flux_direct'][overlap]
                peak=np.unravel_index(np.nanargmax(flux[i]),(120,120))
                print('record 1983',i,'direct/old/overlap',mask[i].sum(),old['direct'].sum(),overlap.sum(),
                      'peak',flux[i][peak],'MLAT',p['mlat'][peak],'MLT',p['mlt'][peak],
                      'MAE',abs(delta).mean(),'max error',abs(delta).max(),'diff>.001',(abs(delta)>.001).sum())
                assert overlap.sum()>6500 and abs(flux[i][peak]-21.19185)<.01
                # Re-bin old detector values with the new pixel mask, independently
                # of the daily routine. Old demo flux included some inactive pixels.
                single=reference.with_name('python.npz')
                if single.exists():
                    with np.load(single,allow_pickle=False) as src:
                        active=(old['raw_img']>1)&(src['flat']>0)
                    m=(old['lat_mag']>60)&(old['inv_saved']>0)&active
                    r=2*(90-old['lat_mag'][m])
                    h=np.deg2rad(old['mlt'][m]*15.)
                    x=np.clip(np.rint(60+r*np.sin(h)).astype(int),0,119)
                    y=np.clip(np.rint(60-r*np.cos(h)).astype(int),0,119)
                    total=np.zeros((120,120))
                    count=np.zeros((120,120))
                    np.add.at(total,(y,x),old['image'][m])
                    np.add.at(count,(y,x),1)
                    same=np.maximum(total,0)*30.166/110/np.maximum(count,1)
                    error=np.max(abs(flux[i][overlap]-same[overlap]))
                    print('max error using same active-pixel rule',error)
                    assert error<1.e-4
        print('PASS')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path',type=Path,nargs='?',default=Path('G:/polar/processed_aacgm/polar_lbhl_aacgm_N_19970110.npz'))
    ap.add_argument('--reference',type=Path,default=Path('G:/polar/lbhl_19970110/results/AACGMv2.npz'))
    args=ap.parse_args()
    check(args.path,args.reference)

