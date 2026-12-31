"""Plot the two independently processed maps and compare only directly sampled cells."""
import json
import numpy as np
from scipy.io import readsav
from polar_uvi import OUT, CONVERSION
from plot_uvi import plt, ScalarMappable, CM, NORM, coverage, draw, save_single

def stats(a,b,mask):
    x,y=a[mask].astype(float),b[mask].astype(float)
    err=y-x
    return dict(cells=len(x),correlation=float(np.corrcoef(x,y)[0,1]),
                idl_mean=float(x.mean()),python_mean=float(y.mean()),
                bias=float(err.mean()),mae=float(np.abs(err).mean()),rmse=float(np.sqrt(np.mean(err**2))),
                max_abs=float(abs(err).max()),over_0p001=int((abs(err)>.001).sum()))

def compare():
    d=readsav(OUT/'idl.sav')
    p=dict(np.load(OUT/'python.npz'))
    assert d.record==p['record']==1983 and np.array_equal(d.raw_img,p['raw_img'])
    a,b=d.flux,p['flux']
    md,fd=coverage(d)
    mp,fp=coverage(p)
    common=md&mp
    assert np.all(np.isfinite(a[common])) and np.all(np.isfinite(b[common]))
    y,x=np.unravel_index(np.argmax(np.where(common,a,-1)),a.shape)
    assert np.unravel_index(np.argmax(np.where(common,b,-1)),b.shape)==(y,x)
    valid=(d.inv_saved>0)&(p['inv_saved']>0)&(d.lat_mag>60)&(p['lat_mag']>60)&(d.raw_img>1)
    mid=(p['mlt'][valid]-d.mlt[valid]+12)%24-12
    report={'unit':'mW/m^2','start_UT':'1997-01-10T20:15:57Z','duration_s':18.4,
            'grid_lat_min':60,'grid_step_deg':.5,'peak_mlat':float(d.alat[y,x]),
            'peak_mlt':float(d.amlt[y,x]),'peak_IDL':float(a[y,x]),'peak_Python':float(b[y,x]),
            'raw_pixel_mismatches':int((d.raw_img!=p['raw_img']).sum()),
            'valid_detector_pixels':int(valid.sum()),
            'mlat_abs_mean_deg':float(abs(d.lat_mag[valid]-p['lat_mag'][valid]).mean()),
            'mlt_abs_mean_seconds':float(abs(mid).mean()*3600),
            'detector_flux':stats(d.image*CONVERSION,p['image']*CONVERSION,valid),
            'direct_bins':stats(a,b,common),'IDL_north_only_vs_Python':stats(d.flux_north,b,common),
            'off_earth_pixels':int((d.lat<-90).sum()),
            'changed_by_north_mask':np.argwhere(d.flux_north!=a).tolist(),
            'grid_differences_over_0.001':[
               dict(row=int(i),column=int(j),mlat=float(d.alat[i,j]),mlt=float(d.amlt[i,j]),
                    IDL=float(a[i,j]),Python=float(b[i,j]),IDL_north=float(d.flux_north[i,j]))
               for i,j in zip(*np.where(common&(np.abs(a-b)>.001)))]}
    print(json.dumps(report,indent=2))
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    np.savez_compressed(OUT/'maps.npz',idl=a,python=b,idl_north=d.flux_north,
                        difference=np.where(common,b-a,np.nan),direct=common,
                        idl_direct=md,python_direct=mp,idl_adjacent=fd,python_adjacent=fp,
                        mlat=p['alat'],mlt=p['amlt'])
    for z,name,title in [(d,'IDL','IDL  /  STUDIO'),(p,'Python','Python')]:
        save_single(z,name,title)
    fig=plt.figure(figsize=(11.2,6.9))
    for left,z,title in [(.032,d,'IDL  /  STUDIO'),(.528,p,'Python')]:
        draw(fig.add_axes([left,.18,.44,.714]),z,title)
    fig.text(.5,.967,'POLAR / UVI     •     LBHL     •     10 JAN 1997     •     20:15:57 UT     •     18.4 s',
             ha='center',va='center',fontsize=11,color='#384254',weight='medium')
    cb=fig.colorbar(ScalarMappable(norm=NORM,cmap=CM),cax=fig.add_axes([.235,.116,.53,.024]),
                    orientation='horizontal',ticks=[0,2,4,6,8,10,12,14,16,18,20,23])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=3,labelsize=9)
    cb.set_label('Estimated electron energy flux  (mW m$^{-2}$)     •     60°–90° MLAT   /   MLT (h)',labelpad=6,fontsize=10)
    fig.savefig(OUT/'comparison.png',dpi=190)
    plt.close(fig)

if __name__=='__main__':
    compare()

