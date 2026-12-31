PRO batch_map,record,image

COMMON CONSTANTS,earth_radius
COMMON AUXIL
COMMON IMGINFO, filseq,ipseq,roti_val,enhance,scal_value, $
  cal_unit,scale,menu_value,coor_value,mark_val,markll,stncd,show_cbar
COMMON ORBIT,orb_gci,att_gci,gc_alt
COMMON PRNTINFO,geob,img_format,pict_index,sav_format
COMMON RECINFO, img_numrecs,begRec,endRec,curRec,recnum
COMMON STATIC,nxpix,nypix,border,ylabl,xcbar,charsiz,xwin,ywin,img_siz
COMMON STRUCTURES
COMMON UCOLORS,green,white,blue,red,black,top_color, $
	ct,cur_ct,num_schemes
COMMON IMAGES,raw_img
COMMON SCALE, min_log_scl,max_log_scl,amp,phi
COMMON STARS, td1
COMMON FLAGS, file_flag,run_flag,list_flag,seqc_flag

; get system variable
system = ii(record).syst + 1

; get orbit and attitude vectors
o_gci = REFORM(orb_gci(*,record))
a_gci = REFORM(att_gci(*,record))

; Determine time array (must be type long)
time = LONARR(2)
time(0) = 1000L*ft(record).year + ft(record).doy
time(1) = (ft(record).hour*3600L + ft(record).minute*60L $
         + ft(record).second)*1000L

; produce rotation matrix: gci -> geo coordinates
ic_gci_to_geo,time,rotm

; get look direction
uvilook,time,o_gci,a_gci,ii(record).dspa,ii(record).filt, $
        versStr,l0,ra,dec,system=system
  ;;PRINT, 'Right ascension of look direction (in degrees):', ra
  ;;PRINT, 'Right ascension of look direction (in hours):  ', $
  ;;  dh_to_hmsm(ra/15.)
  ;;PRINT, 'Declination of look direction (in decimal degrees):', dec
  ;;PRINT, 'Declination of look direction (in deg:min:sec):  ', $
  ;;  dh_to_hmsm(dec)

; Correct boresight direction using stars
IF mop.stars[1] THEN correct_boresight,l0,a_gci,system,mop.ny,mop.nz

; *** print corrected right ascension and declination ***
IF mop.stars[1] THEN BEGIN
  vector_to_ra_dec, l0[0], l0[1], l0[2], ra, dec

    ;;PRINT, 'Corrected right ascension of look direction:', ra
    ;;PRINT, 'Corrected right ascension of look direction (in hours):  ', $
    ;;  dh_to_hmsm(ra/15.)
    ;;PRINT, 'Corrected declination of look direction:', dec
    ;;PRINT, 'Corrected declination of look direction (in deg:min:sec):  ', $
    ;;  dh_to_hmsm(dec)
  
ENDIF
; ***

; get lat lon
;ptg,system,time,l0,a_gci,o_gci,emis_hgt,lat,lon,/geodetic

; *** get latitude and longitude and right ascension and declination
; and geocentric X, Y, and Z position for each pixel ***
ptg, system, time, l0, a_gci, o_gci, emis_hgt, lat, lon, /GEODETIC, $
  /GETRA, RA = ra_arr, DEC = dec_arr, $
  POSX = posx, POSY = posy, POSZ = posz
; ***

; find the lat and lon for the subsatellite point
; and the radial position of the spacecraft
o_geo = TRANSPOSE(TRANSPOSE(rotm) # o_gci)
o_geo = unit_vec(o_geo)
sslat = ASIN(o_geo(2))/!DTOR
sslon = ATAN(o_geo(1),o_geo(0))/!DTOR
rsat = vec_norm(o_gci)
norm_rsat = rsat/earth_radius

; plot geocentric altitude and housekeeping in lower window


; initialize dummy values
dayglo  = REPLICATE(0.,nxpix,nypix)
sza     = REPLICATE(0.,nxpix,nypix)
inv_los = REPLICATE(1.,nxpix,nypix)
los     = REPLICATE(1.,nxpix,nypix)

; find the LOS correction for all pixels
;doarealos = menu_value(1) + menu_value(2) + menu_value(4)
doarealos = menu_value(1) + menu_value(4)
IF (doarealos GT 0) THEN BEGIN
;print, 'Stopped before calling area_los'
;stop
  IF (ii(record).filt EQ 4) THEN $
    area_los,rsat,sslat,sslon,lat,lon,system,area,los,inv_los
; *** MOF 3/23/2005 ***
; add IF statement so large angle pixels are removed for non-LBHL filters
  IF (ii(record).filt NE 4) THEN BEGIN
    ;;PRINT, 'Warning!  Performing LOS correction for filter ', $
    ;;  ii(record).filt
    area_los,rsat,sslat,sslon,lat,lon,system,area,los,inv_los, $
      NOT_LBHL = 1
  ENDIF
; ***
ENDIF

; create dayglow model image
; *** MOF 4/07/2004 ***
; calculate sza if saving structure
;dodayglow = menu_value(2) + menu_value(4)
dodayglow = menu_value(2) + menu_value(4) + sav_format[8]
IF (dodayglow GT 0) THEN BEGIN
; find the solar zenith angle for all pixels
  get_sza,ii(record).uthr,FIX(ft(record).year),FIX(ft(record).month), $
    FIX(ft(record).day),lat,lon,sza
  dodayglow2 = menu_value(2) + menu_value(4)
  IF (dodayglow2 GT 0) THEN BEGIN
; create an image dimensioned array of model dayglow values
    szang = FINDGEN(151)
    model = amp*cos(phi*szang*!dtor)^2
    dum = min(model,subs)
    model[subs:150] = 0.
    spl = SPL_INIT(szang,model)
    dayglo = SPL_INTERP(szang,model,spl,sza)
  ENDIF
ENDIF

image = ( image*inv_los - dayglo ) 
inv_saved=inv_los

sav_img = image

; transform image to MLT dial format
dosav = (FIX(TOTAL(sav_format(1:*))) + menu_value(4) + coor_value) < 1
IF dosav THEN BEGIN
  geo_to_apex,lat,lon,lat_mag,lon_mag,apexfile
  utsec = 3600L*ft(record).hour + 60L*ft(record).minute + ft(record).second
  mlt = get_mlt(ft(record).year,ft(record).doy,utsec,lon_mag,sslon)
  geo2mlt,image,lat_mag,mlt,mlt_img,alat,amlt,norm_rsat,record

  sav_mlt_img = mlt_img

ENDIF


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
root='G:/polar/raw_data/'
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
