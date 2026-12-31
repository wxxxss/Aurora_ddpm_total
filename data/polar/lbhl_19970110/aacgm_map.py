"""Reproject the Polar/UVI 1997-01-10 exposure using AACGM-v2 at 120 km."""
import datetime as dt
import json
import aacgmv2
import numpy as np
from polar_uvi import OUT, project, CONVERSION
from plot_uvi import coverage, draw, save_single, plt, ScalarMappable, CM, NORM


def main():
    with np.load(OUT/'python.npz') as src:
        apex = dict(src)
    time = dt.datetime(1997, 1, 10, 20, 15, 57)
    assert int(apex['record']) == 1983 and round(float(apex['ut'])*3600) == 72957
    lat, lon = apex['lat'], apex['lon']
    valid = (apex['inv_saved'] > 0) & np.isfinite(lat+lon+apex['image']) & (abs(lat)<=90)
    a, b, t = aacgmv2.get_aacgm_coord_arr(
        lat[valid], (lon[valid]+180)%360-180, np.full(valid.sum(),120.), time)
    aa = {k:apex[k] for k in ['raw_img','lat','lon','image','inv_saved']}
    for name,values in [('lat_mag',a),('lon_mag',b),('mlt',t%24)]:
        aa[name] = np.full(lat.shape,np.nan)
        aa[name][valid] = values
    valid &= np.isfinite(aa['lat_mag']+aa['lon_mag']+aa['mlt'])
    # Keep STUDIO binning consistent with the previous APEX image.
    flux,counts,filled,alat,amlt = project(aa['image'],aa['lat_mag'],aa['mlt'],valid)
    aa.update(flux=flux,counts=counts,filled=filled,alat=alat,amlt=amlt)
    direct,adjacent = coverage(aa)
    np.savez_compressed(OUT/'AACGMv2.npz', **aa, direct=direct,adjacent=adjacent,
                        flux_direct=np.where(direct,flux,np.nan),height_km=120,
                        time_utc=time.isoformat()+'Z',unit='mW/m^2',version=aacgmv2.__version__)
    shared = valid & (apex['raw_img']>1) & (apex['lat_mag']>60) & (aa['lat_mag']>60)
    dlat = aa['lat_mag'][shared]-apex['lat_mag'][shared]
    dmin = ((aa['mlt'][shared]-apex['mlt'][shared]+12)%24-12)*60
    imax = np.unravel_index(np.argmax(np.where(shared,apex['image'],-np.inf)),lat.shape)
    stats = dict(aacgmv2=aacgmv2.__version__,shared_pixels=int(shared.sum()),
                 median_abs_mlat_deg=float(np.median(abs(dlat))),
                 median_abs_mlt_minutes=float(np.median(abs(dmin))),
                 brightest_pixel_flux=float(apex['image'][imax]*CONVERSION))
    for label,z in [('APEX',apex),('AACGMv2',aa)]:
        mask,_ = coverage(z)
        i = np.unravel_index(np.argmax(np.where(mask,z['flux'],-np.inf)),flux.shape)
        stats[label] = dict(peak_grid_flux=float(z['flux'][i]),peak_grid_lat=float(z['alat'][i]),
                            peak_grid_mlt=float(z['amlt'][i]),direct_cells=int(mask.sum()),
                            brightest_pixel_lat=float(z['lat_mag'][imax]),brightest_pixel_mlt=float(z['mlt'][imax]))
    report = json.dumps(stats,indent=2)
    print(report)
    (OUT/'AACGMv2_stats.json').write_text(report,encoding='utf8')
    save_single(aa,'AACGMv2','AACGM-v2')
    fig=plt.figure(figsize=(11.2,6.9))
    for left,z,title in [(.032,apex,'APEX  /  STUDIO'),(.528,aa,'AACGM-v2')]:
        draw(fig.add_axes([left,.18,.44,.714]),z,title)
    fig.text(.5,.967,'POLAR / UVI     •     LBHL     •     10 JAN 1997     •     20:15:57 UT     •     120 km',
             ha='center',va='center',fontsize=11,color='#384254')
    cb=fig.colorbar(ScalarMappable(norm=NORM,cmap=CM),cax=fig.add_axes([.235,.116,.53,.024]),
                    orientation='horizontal',ticks=[0,2,4,6,8,10,12,14,16,18,20,23])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=3,labelsize=9)
    cb.set_label('Estimated electron energy flux  (mW m$^{-2}$)     •     60°–90° MLAT   /   MLT (h)',labelpad=6,fontsize=10)
    fig.savefig(OUT/'APEX_AACGMv2.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
