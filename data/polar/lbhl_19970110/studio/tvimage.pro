PRO TVimage,image,BOTTOM=bottom,KEEP_ASPECT_RATIO=keep,NCOLORS=ncolors,$
						POSITION=position,_EXTRA=extra

ON_ERROR,1

psDevice = (!D.NAME EQ 'PS')

np = N_PARAMS()

IF np EQ 0 THEN MESSAGE, 'Must pass a 2D image argument.'

s=SIZE(image)
IF s(0) NE 2 THEN MESSAGE, 'Image must be 2D'
imgXsize = FLOAT(s(1))
imgYsize = FLOAT(s(2))

IF N_ELEMENTS(position) EQ 0 THEN position = [0.15,0.15,0.85,0.85] $
		ELSE position = FLOAT(position)

IF KEYWORD_SET(keep) THEN BEGIN

		ratio = FLOAT(imgYsize)/imgXsize

		trialX = (position(2) - position(0))*!D.X_VSize
		trialY = trialX*ratio
		IF trialY GT !D.Y_VSize THEN BEGIN
			trialY = (position(3) - position(1))*!D.Y_VSize
			trialX = trialY/ratio
		ENDIF

		position(0) = ((!D.X_VSize - trialX)/2.0)/!D.X_VSize
		position(2) = (position(0)*!D.X_VSize + trialX)/FLOAT(!D.X_VSize)
    position(1) = ((!D.Y_VSize - trialY)/2.0)/!D.Y_VSize
    position(3) = (position(0)*!D.Y_VSize + trialY)/FLOAT(!D.Y_VSize)

ENDIF

IF N_ELEMENTS(ncolors) EQ 0 THEN BEGIN
	IF psDevice THEN BEGIN
		oldDevice = !D.NAME
		SET_PLOT, 'X'

		WINDOW,/FREE,/PIXMAP,XSIZE=10,YSIZE=10
		WDELETE,!D.WINDOW

		ncolors = !D.N_COLORS
		set_plot,oldDevice
	ENDIF ELSE ncolors = !D.N_COLORS
ENDIF

IF N_ELEMENTS(bottom) EQ 0 THEN bottom = 0B

xsize = (position(2) - position(0))*!D.X_VSize
ysize = (position(3) - position(1))*!D.Y_VSize
xstart = position(0)*!D.X_VSize
ystart = position(1)*!D.Y_VSize

;thisImage = BYTSCL(image, TOP=ncolors-1) + bottom

thisImage = image

IF psDevice THEN BEGIN

	TV,thisImage,xstart,ystart,XSIZE=xsize,YSIZE=ysize,_EXTRA=extra

ENDIF ELSE BEGIN

;	TV,CONGRID(thisImage,CEIL(xsize),CEIL(ysize),/INTERP),$
	TV,CONGRID(thisImage,CEIL(xsize),CEIL(ysize)),$
		xstart,ystart,_EXTRA=extra

ENDELSE
END
