PRO get_user_info

COMMON READ_PATHS,img_path,orb_path,att_path,dsp_path,nrt_path
COMMON WRITE_PATHS,gif_path,pic_path,psc_path,nrg_path,sav_path
COMMON AUXIL,clat,clon,apexfile,emis_hgt,szang,model,f13_pri, $
             f13_sec,bkg_img,td1_file,psl_file,mask_file
;stop
; read paths (e.g., att_path = '/Kanga/Roo')
;fil_path = '/mydisks/uvi0/polar/uvi/uvi-utils/studio'
;img_path = '/mydisks/uvi1/polar/L1'
;orb_path = '/mydisks/uvi1/polar/PO_OR_PRE'
;att_path = '/mydisks/uvi1/polar/PO_AT_PRE'
;dsp_path = '/mydisks/uvi1/polar/PO_PA_DEF'
;nrt_path = '/mydisks/uvi1/polar/NRT'

data_dir =   'C:\Polar\DATA\'
source_dir = 'C:\Polar\UVI_SOFT\' 

fil_path = source_dir+'STUDIO' ;'/mydisks/uvi0/polar/uvi/uvi-utils/studio'
img_path = data_dir+'IMG' ;'/mydisks/uvi1/polar/L1'
orb_path = data_dir+'ORB' ;'/mydisks/uvi1/polar/PO_OR_PRE'
att_path = data_dir+'ATT' ;'/mydisks/uvi1/polar/PO_AT_PRE'
dsp_path = data_dir+'DSP' ;'/mydisks/uvi1/polar/PO_PA_DEF'
nrt_path = data_dir+'NRT' ;'/mydisks/uvi1/polar/NRT'

; write paths (e.g., mlt_path = '/Winnie/Ther/Pooh')
;gif_path = '.'
;pic_path = '.'
;psc_path = '.'
;nrg_path = '.'
;sav_path = '.'

gif_path = data_dir+'GIF' ;'.'
pic_path = data_dir+'TMP' ;'.'
psc_path = data_dir+'PSC' ;'.'
nrg_path = data_dir+'TMP' ;'.'
sav_path = data_dir+'SAV' ;'.'

; apex interpolates file
apexfile = fil_path + '/apexarry.sav'

; platform slews list file
psl_file = fil_path + '/platform_slews.list'

; mask file
mask_file = fil_path + '/mask.sav'

; TD1 UV star file
td1_file = fil_path + '/td1_star.sav'

tmp = FINDFILE(fil_path + '/ciamap.sav',COUNT=count)
IF (count EQ 1) THEN RESTORE,fil_path + '/ciamap.sav' ELSE $
  PRINT,'File ciamap.sav required for plotting continents'

; tmp = FINDFILE(fil_path + '/bkg_img.sav',COUNT=count)
; IF (count EQ 1) THEN RESTORE,fil_path + '/bkg_img.sav',/ver
bkg_img = REPLICATE(28.,200,228)

tmp = FINDFILE(fil_path + '/f13_pri.sav',COUNT=count)
IF (count EQ 1) THEN RESTORE,fil_path + '/f13_pri.sav',/ver

;tmp = FINDFILE(fil_path + '/f13_sec.sav',COUNT=count)
;IF (count EQ 1) THEN RESTORE,fil_path + '/f13_sec.sav',/ver

tmp = FINDFILE(fil_path + '/ffd_sec.sav',COUNT=count)
IF (count EQ 1) THEN RESTORE,fil_path + '/ffd_sec.sav',/ver
f13_sec = ffd_sec

; tmp = FINDFILE(fil_path + '/dayglow.sav',COUNT=count)
; IF (count EQ 1) THEN RESTORE,fil_path + '/dayglow.sav',/ver

; Select emission height (120 km is usual)
emis_hgt = 120.

END
