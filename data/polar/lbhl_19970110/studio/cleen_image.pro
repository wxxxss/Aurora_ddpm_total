FUNCTION cleen_image,image,mask,SmScale=SmScale,THold=THold, $
              BadCount=BadCount,Pedestal=Pedestal

; Initialize parameters
sz = SIZE(image)
IF ( N_ELEMENTS(SmScale) EQ 0 ) THEN SmScale = 6.
IF ( N_ELEMENTS(THold) EQ 0 ) THEN THold = [6.,3.]
IF ( N_ELEMENTS(Pedestal) EQ 0 ) THEN Pedestal = 0.
lim = THold[0]
active = WHERE(mask EQ 1,count)

loop = 1
WHILE loop DO BEGIN

;PRINT,'lim = ',lim

tmp_img = mask*(image-Pedestal)
valid = WHERE(mask EQ 1,count)

; Smooth image
tmp_img = smooth_image(tmp_img,SmScale)

; Find deviates normalized to standard deviation
diff = (image-28.) - tmp_img
stdv = SQRT( (MOMENT(diff(valid)))[1] )

; Find outliers and set mask to 0. at these points
badd = WHERE(diff/stdv GT lim, BadCount)
IF (BadCount GT 0) THEN mask(badd) = 2
;print,'bad = ',BadCount

show = 0
IF show THEN BEGIN
  psz = sz
  psz[1] = 3*psz[1]
  panel = MAKE_ARRAY(/FLOAT,SIZE=psz)
  scale = 10.0
  panel[0,0] = scale*(image-28.)
  panel[sz[1],0] = scale*mask*(image-28.)
  panel[2*sz[1],0] = 255*mask
  display,panel,res=2,winid=winid
  PRINT,'press 1 to continue, 0 to quit'
  loop = GET_KBRD(1)
  loop = FIX(loop)
ENDIF

loop = 1
lim = 0.95*lim
IF (lim LT THold[1]) THEN loop = 0

ENDWHILE

bndx = WHERE(mask EQ 2, BadCount)
IF (BadCount GT 0) THEN BEGIN
  out_img = image - Pedestal
  out_img[bndx] = tmp_img[bndx]
  out_img = out_img + Pedestal
ENDIF ELSE out_img = image

RETURN, out_img


END

