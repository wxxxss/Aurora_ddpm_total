;--------------------------------------------------------------


FUNCTION interp2p,x1,x2,x,f1,f2

RETURN, f1 + (f2-f1)*(x-x1)/(x2-x1)

END

;--------------------------------------------------------------

FUNCTION favg3p,x1,x2,x3,f1,f2,f3

RETURN, 0.5*( f2 + ( f1*(x2-x1) + f3*(x3-x2) )/(x3-x1) )

END

;--------------------------------------------------------------

FUNCTION favg4p,x1,x2,x3,x4,f1,f2,f3,f4

RETURN, 0.5*( f1*(x2-x1) + f2*(x3-x1) + f3*(x4-x2) $
            + f4*(x4-x3) )/(x4-x1) 

END

;--------------------------------------------------------------

FUNCTION favg5p,x1,x2,x3,x4,x5,f1,f2,f3,f4,f5

RETURN, 0.5*( f1*(x2-x1) + f2*(x3-x1) + f3*(x4-x2) $
            + f4*(x5-x3) + f5*(x5-x4) )/(x5-x1) 

END

;--------------------------------------------------------------

FUNCTION favg6p,x1,x2,x3,x4,x5,x6,f1,f2,f3,f4,f5,f6

RETURN, 0.5*( f1*(x2-x1) + f2*(x3-x1) + f3*(x4-x2) $
            + f4*(x5-x3) + f5*(x6-x4) + f6*(x6-x5) )/(x6-x1) 

END

;--------------------------------------------------------------

FUNCTION favg7p,x1,x2,x3,x4,x5,x6,x7,f1,f2,f3,f4,f5,f6,f7

RETURN, 0.5*( f1*(x2-x1) + f2*(x3-x1) + f3*(x4-x2) $
            + f4*(x5-x3) + f5*(x6-x4) + f6*(x7-x5) $
            + f7*(x7-x6) )/(x7-x1) 

END

;--------------------------------------------------------------

PRO interp_angles,dsp_uth,dsp_ang,img_numrecs,img_uth,img_ang,img_rate

; img_ang will be returned with the interpolated dsp angles 
img_ang = FLTARR(img_numrecs)

; find the DSP records (j1,j2) that bracket the beginning of the IP
dsp_numrecs = (SIZE(dsp_uth))(1)
j1 = FLOOR(interpol(indgen(dsp_numrecs),dsp_uth,img_uth))
j2 = j1 + 1

; find the DSP records (j3,j4) that bracket the end of the IP
ip_end = img_uth + 9.2*img_rate/3600.
j3 = FLOOR(interpol(indgen(dsp_numrecs),dsp_uth,ip_end))
j4 = j3 + 1

; diagnostic: test if indiced out of bounds
off = WHERE(j1 LT 0, count)
IF (count GT 0) THEN PRINT,'WARNING! j1 < 0 ',count
off = WHERE(j2 GE dsp_numrecs, count)
IF (count GT 0) THEN PRINT,'WARNING! j2 > numrecs ',count
off = WHERE(j3 LT 0, count)
IF (count GT 0) THEN PRINT,'WARNING! j3 < 0 ',count
off = WHERE(j4 GE dsp_numrecs, count)
IF (count GT 0) THEN PRINT,'WARNING! j4 > numrecs ',count

; find dsp angles interpolated to the beginning and end
; of the integration period
f1 = interp2p(dsp_uth[j1],dsp_uth[j2],img_uth, $
              dsp_ang[j1],dsp_ang[j2])
f2 = interp2p(dsp_uth[j3],dsp_uth[j4],ip_end, $
              dsp_ang[j3],dsp_ang[j4])

; save record of how many dsp records fall with the image IP
nip_ndx = INTARR(img_numrecs)-1

; 0 dsp table records in the IP
ndx = WHERE(j1 EQ j3,count0)
;print,'0 between: ',count0
IF count0 GT 0 THEN img_ang[ndx] = 0.5*(f1[ndx] + f2[ndx])
nip_ndx[ndx] = 0

; 1 dsp table record in the IP
ndx = WHERE(j2 EQ j3,count1)
;print,'1 between: ',count1
IF count1 GT 0 THEN img_ang[ndx] = $
  favg3p(img_uth[ndx],dsp_uth[j2[ndx]],ip_end[ndx], $
         f1[ndx],dsp_ang[j2[ndx]],f2[ndx])
nip_ndx[ndx] = 1

; 2 dsp table records in the IP
ndx = WHERE(j3-j2 EQ 1,count2)
;print,'2 between: ',count2
IF count2 GT 0 THEN BEGIN
  img_ang[ndx] = $
  favg4p(img_uth[ndx],dsp_uth[j2[ndx]],dsp_uth[j3[ndx]],ip_end[ndx], $
         f1[ndx],dsp_ang[j2[ndx]],dsp_ang[j3[ndx]],f2[ndx])
nip_ndx[ndx] = 2
ENDIF

; 3 dsp table records in the IP
ndx = WHERE(j3-j2 EQ 2,count3)
;print,'3 between: ',count3
IF count3 GT 0 THEN BEGIN
  img_ang[ndx] = $
  favg5p(img_uth[ndx],dsp_uth[j2[ndx]],dsp_uth[j2[ndx]+1], $
         dsp_uth[j3[ndx]],ip_end[ndx], $
         f1[ndx],dsp_ang[j2[ndx]],dsp_ang[j2[ndx]+1],dsp_ang[j3[ndx]],f2[ndx])
nip_ndx[ndx] = 3
ENDIF

; 4 dsp table records in the IP
ndx = WHERE(j3-j2 EQ 3,count4)
;print,'4 between: ',count4
IF count4 GT 0 THEN BEGIN
  img_ang[ndx] = $
  favg6p(img_uth[ndx],dsp_uth[j2[ndx]],dsp_uth[j2[ndx]+1], $
         dsp_uth[j2[ndx]+2],dsp_uth[j3[ndx]],ip_end[ndx], $
         f1[ndx],dsp_ang[j2[ndx]],dsp_ang[j2[ndx]+1], $
         dsp_ang[j2[ndx]+2],dsp_ang[j3[ndx]],f2[ndx])
nip_ndx[ndx] = 4
ENDIF

; 5 dsp table records in the IP
ndx = WHERE(j3-j2 EQ 4,count5)
;print,'5 between: ',count4
IF count5 GT 0 THEN BEGIN
  img_ang[ndx] = $
  favg7p(img_uth[ndx],dsp_uth[j2[ndx]],dsp_uth[j2[ndx]+1], $
         dsp_uth[j2[ndx]+2],dsp_uth[j2[ndx]+3], $
         dsp_uth[j3[ndx]],ip_end[ndx], $
         f1[ndx],dsp_ang[j2[ndx]],dsp_ang[j2[ndx]+1], $
         dsp_ang[j2[ndx]+2],dsp_ang[j2[ndx]+3], $
         dsp_ang[j3[ndx]],f2[ndx])
nip_ndx[ndx] = 5
ENDIF

; other
bad_recs = img_numrecs-count0-count1-count2-count3-count4-count5
IF (bad_recs GT 0) THEN print, $
   'Number of images for which interpolations not made: ',bad_recs
ndx = WHERE(nip_ndx LT 0,count)
IF count GT 0 THEN BEGIN
  print,'bad indices ',ndx
  print,dsp_uth[ndx-1],dsp_uth[ndx],dsp_uth[ndx+1]
  print,dsp_ang[ndx-1],dsp_ang[ndx],dsp_ang[ndx+1]
ENDIF

;irate = img_rate
;idsp = img_ang
;iuth = img_uth
;tdsp = dsp_ang
;tuth = dsp_uth
;save,j1,j2,j3,j4,f1,f2,irate,idsp,iuth,ip_end,tdsp,tuth,nip_ndx, $
;  file='dsp.sav'

END
