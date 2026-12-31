PRO load_files

COMMON AUXIL,clat,clon,apexfile,emis_hgt,szang,model,f13_pri, $
             f13_sec,bkg_img,td1_file,psl_file,mask_file
COMMON STRUCTURES

; apex interpolates file
apexfile = path.aux + 'apexarry.sav'

; platform slews list file
psl_file = path.aux + 'platform_slews.list'

; mask for cleening image
mask_file = path.aux + 'mask.sav'

; TD1 UV star file
td1_file = path.aux + 'td1.sav'

tmp = FINDFILE(path.aux + 'ciamap.sav',COUNT=count)
IF (count EQ 1) THEN RESTORE,path.aux + 'ciamap.sav' ELSE $
  PRINT,'File ciamap.sav required for plotting continents'

; tmp = FINDFILE(path.aux + 'bkg_img.sav',COUNT=count)
; IF (count EQ 1) THEN RESTORE,path.aux + 'bkg_img.sav',/ver
bkg_img = REPLICATE(28.,200,228)

tmp = FINDFILE(path.aux + 'f13_pri.sav',COUNT=count)
IF (count EQ 1) THEN RESTORE,path.aux + 'f13_pri.sav',/ver

tmp = FINDFILE(path.aux + 'f13_sec.sav',COUNT=count)
IF (count EQ 1) THEN RESTORE,path.aux + 'f13_sec.sav',/ver

tmp = FINDFILE(path.aux + 'ffd_sec.sav',COUNT=count)
IF (count EQ 1) THEN RESTORE,path.aux + 'ffd_sec.sav',/ver
f13_sec = ffd_sec

;tmp = FINDFILE(path.aux + 'dayglow.sav',COUNT=count)
;IF (count EQ 1) THEN RESTORE,path.aux + 'dayglow.sav',/ver

; Select emission height (120 km is usual)
emis_hgt = 120.

END
