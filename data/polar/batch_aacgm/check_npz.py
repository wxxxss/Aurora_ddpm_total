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
        assert mask.shape==(n,80,96)
        assert p['schema'].item()=='polar-lbhl-aacgm-v2-80x96'
        sign=1 if p['hemisphere'].item()=='N' else -1
        assert np.array_equal(p['mlat'],sign*np.arange(50.25,90,.5))
        assert np.array_equal(p['mlt'],np.arange(.125,24,.25))
        assert np.array_equal(p['mlat_edges'],sign*np.linspace(50,90,81))
        assert np.array_equal(p['mlt_edges'],np.linspace(0,24,97))
        assert p['domain'].shape==(80,96) and p['domain'].all()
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
                peak=np.unravel_index(np.nanargmax(flux[i]),(80,96))
                print('record 1983',i,'direct',mask[i].sum(),'50-60',mask[i,:20].sum(),
                      'peak',flux[i][peak],'MLAT',p['mlat'][peak[0]],'MLT',p['mlt'][peak[1]],
                      'n_obs',counts[i][peak],'n_cleaned',p['n_cleaned'][i][peak])
                assert mask[i].sum()==4631 and mask[i,:20].sum()==748
                assert peak==(46,91) and abs(flux[i][peak]-19.44385)<.001
                # Cross-check raw 228 x 200 detector arrays with an independent
                # histogram. Do not use the old projected map.
                single=reference.with_name('python.npz')
                if single.exists():
                    with np.load(single,allow_pickle=False) as src:
                        active=(old['raw_img']>1)&(src['flat']>0)
                    m=(old['lat_mag']>=50)&(old['inv_saved']>0)&active
                    assert m.shape==(228,200)
                    coords=(old['lat_mag'][m],old['mlt'][m]%24)
                    edges=[p['mlat_edges'],p['mlt_edges']]
                    count=np.histogram2d(*coords,bins=edges)[0]
                    total=np.histogram2d(*coords,bins=edges,weights=old['image'][m])[0]
                    assert np.array_equal(count,counts[i])
                    same=np.maximum(total,0)*30.166/110/np.maximum(count,1)
                    error=np.max(abs(flux[i][mask[i]]-same[mask[i]]))
                    print('detector pixels',int(count.sum()),'histogram max error',error)
                    assert error<1.e-4
        print('PASS')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path',type=Path,nargs='?',default=Path('G:/polar/processed_aacgm/polar_lbhl_aacgm_N_19970110_80x96.npz'))
    ap.add_argument('--reference',type=Path,default=Path('G:/polar/lbhl_19970110/results/AACGMv2.npz'))
    args=ap.parse_args()
    check(args.path,args.reference)

