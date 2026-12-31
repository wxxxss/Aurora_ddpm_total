FUNCTION dh_to_hmsm, dh

; converts decimal hours to hours, minutes, decimal seconds

value = ABS(dh)

hour = FIX(value)
minute = FIX((value - hour)*60.D)
min_ge_60 = WHERE(minute GE 60, count_min_ge_60)
IF (count_min_ge_60 NE 0) THEN BEGIN
  minute[min_ge_60] = minute[min_ge_60] - 60
  hour[min_ge_60] = hour[min_ge_60] + 1
ENDIF

second = (((value - hour)*60.D) - minute)*60.D
;second = ROUND(second*1000.D)/1000.D
sec_ge_60 = WHERE(second GE 60, count_sec_ge_60)
IF (count_sec_ge_60 NE 0) THEN BEGIN
  second[sec_ge_60] = second[sec_ge_60] - 60
  minute[sec_ge_60] = minute[sec_ge_60] + 1
  min_ge_60 = WHERE(minute GE 60, count_min_ge_60)
  IF (count_min_ge_60 NE 0) THEN BEGIN
    minute[min_ge_60] = minute[min_ge_60] - 60
    hour[min_ge_60] = hour[min_ge_60] + 1
  ENDIF
ENDIF

sec_lt_10 = WHERE(second LT 10., count_sec_lt_10)

result = STRARR(N_ELEMENTS(value))
FOR i = 0, N_ELEMENTS(value)-1 DO BEGIN
  ndx = WHERE(i EQ sec_lt_10, count)
  IF (count EQ 0) THEN $
    result[i] = STRING(hour[i], minute[i], second[i], $
                  FORMAT = "(i2.2, ':', i2.2, ':', d6.3)") $
  ELSE $
   result[i] = STRING(hour[i], minute[i], second[i], $
                 FORMAT = "(i2.2, ':', i2.2, ':0', d5.3)")
ENDFOR

neg = WHERE(dh LT value, count_neg)
IF (count_neg GT 0) THEN result[neg] = '-' + result[neg]

IF (N_ELEMENTS(value) EQ 1) THEN result = result[0]

RETURN, result

END
