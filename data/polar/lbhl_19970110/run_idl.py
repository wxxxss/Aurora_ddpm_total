"""Run the supplied STUDIO 6.4 routines without opening its widgets (Windows)."""
from pathlib import Path
import subprocess
import re
import zipfile
import sys

BASE = Path(__file__).resolve().parent
IDL = Path(r'D:\Program Files\Exelis\IDL85\bin\bin.x86\idl.exe')
DATA = Path(r'G:\polar\raw_data')
ZIP = Path(r'D:\下载\5197084.zip')
OUT = BASE / 'results'
STUDIO = BASE / 'studio'
def prepare():
    STUDIO.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if not (STUDIO/'studio.pro').exists():
        with zipfile.ZipFile(ZIP) as z:
            for f in z.namelist():
                if f.endswith(('.pro','.sav','.list','.studio')):
                    z.extract(f, STUDIO)

def run():
    prepare()
    code = (STUDIO/'studio.pro').read_text('latin1')
    # Use STUDIO's img_map through the projection. Omit the GUI and graphics only.
    body = code[code.index('PRO img_map,record'):code.index('IF sav_format(5) THEN BEGIN',code.index('PRO img_map,record'))]
    body = body.replace('PRO img_map,record,image,cal_img,header,hskpng','PRO batch_map,record,image')
    body = body.replace('plot_orbit,record,sslat,sslon','')
    body += """
flux=mlt_img*(30.166/110.)
north=lat_mag
invalid=where((lat lt -90.) or (lat_mag lt 0.) or (inv_saved le 0.),nc)
if nc gt 0 then north[invalid]=0.
geo2mlt,image,north,mlt,filtered,alat,amlt,norm_rsat,record
flux_north=filtered*(30.166/110.)
angle=ii[record].dspa
ut=ii[record].uthr
save,flux_north,record,raw_img,image,flux,mlt_img,lat_mag,lon_mag,mlt,lat,lon,inv_saved,sza,dayglo,alat,amlt,o_gci,a_gci,l0,rotm,angle,ut,filename='../results/idl.sav'
end
"""
    body = body.replace('UNDEFINE,inv_los','inv_saved=inv_los')
    # Log messages from the auxiliary readers without widget access.
    body += """
pro display_message,msg,erase_screen=e,wait=w
print,msg
end
pro batch_uvi
common structures
common ids
common recinfo
common sfids
common imginfo
common static
common constants
common scale
common prntinfo
common auxil
openw,logfile,'../results/idl.log',/get_lun
catch,err
if err ne 0 then begin
  catch,/cancel
  printf,logfile,!error_state.msg
  help,/traceback,output=trace
  printf,logfile,trace
  free_lun,logfile
  return
endif
printf,logfile,!version
init_structures
path.aux=check_for_backslash(file_expand_path('.'))
load_files
init_calib
earth_radius=6371.d
nxpix=200
nypix=228
amp=76.
phi=0.83
mop={latmin:60,stars:[0,0],ny:0,nz:0}
menu_value=[1,1,1,0,0,0,0]
sav_format=intarr(9)
cal_unit=2
coor_value=1
ymd=['1997','01','10']
root='DATADIR/'
img_id=cdf_open(root+'IMG/po_level1_uvi_19970110_v01.cdf')
orb_id=cdf_open(root+'ORB/po_or_def_19970110_v01.cdf')
att_id=cdf_open(root+'ATT/po_at_def_19970110_v01.cdf')
dsp_id=cdf_open(root+'DSP/po_pa_def_19970110_v05.cdf')
dsp_prev_id=cdf_open(root+'DSP/po_pa_def_19970109_v05.cdf')
read_housekeeping,flag
ft=replicate({frame_time,year:0,month:0,day:0,hour:0,minute:0,second:0,doy:0,dop:0},img_numrecs)
for rec=0,img_numrecs-1 do get_frm_time,img_id,rec,ii(rec).rate
ii.uthr=ft.hour+ft.minute/60.+ft.second/3600.
early=where(ft.dop lt ft[img_numrecs-1].dop,num)
if num gt 0 then ii[early].uthr=ii[early].uthr-24.
init_orb_time
init_att_time
get_dsp_angles,pre=1
record=1983L
printf,logfile,ft[record],ii[record]
flush,logfile
get_calibrated_image,record,cal_img,ok
if ok eq 0 then message,'Calibration failed'
batch_map,record,cal_img
printf,logfile,'OK'
free_lun,logfile
end
""".replace('DATADIR',DATA.as_posix())
    (STUDIO/'batch_uvi.pro').write_text(body,encoding='latin1')
    ini = (STUDIO/'ini.pro').read_text('latin1')
    commands = re.findall(r'(?m)^\.run .+',ini)
    (STUDIO/'run.pro').write_text("\n".join(["cd,'"+str(STUDIO)+"'",*commands,'.run batch_uvi','batch_uvi','exit','']),encoding='ascii')
    log = OUT/'idl.log'
    log.write_text('Batch failed before startup')
    subprocess.run([str(IDL),str(STUDIO/'run.pro')],cwd=STUDIO,timeout=75,check=True,
                   creationflags=subprocess.CREATE_NO_WINDOW)
    print(log.read_text('latin1'))
    if not log.read_text('latin1').strip().endswith('OK'):
        sys.exit(1)

if __name__ == '__main__':
    run()

