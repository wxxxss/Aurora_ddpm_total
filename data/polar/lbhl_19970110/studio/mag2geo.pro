PRO mag2geo, mlat, mlon, geoglat, geoglon, apexfile

if n_elements(data) le 0 then begin
   alon = fltarr(361,181)
   alat = fltarr(361,181)
   openr, unit, apexfile, /get_lun, /xdr
   readu, unit, alat
   readu, unit, alon
   free_lun, unit
endif

glat = fltarr(361,181)
glon = fltarr(361,181)

geoglon = findgen(361)
salon = sin(!DTOR*alon)
calon = cos(!DTOR*alon)

for i=0,180 do begin
  geoglat = make_array(i,181,/float)
  sapexlon = interpolate(salon, ((geoglon+360) mod 360), geoglat + 90)
  capexlon = interpolate(calon, ((geoglon+360) mod 360), geoglat + 90)
  apexlon = atan(sapexlon,capexlon)/!DTOR
  apexlat = interpolate(alat, ((geoglon+360) mod 360), geoglat + 90)
  glat[*,i] = apexlat
  glon[*,i] = apexlon
endfor

maglon = replicate(0.,181)
maglat = findgen(181)

sglon = sin(!DTOR*glon)
cglon = cos(!DTOR*glon)
sgeoglon = interpolate(sglon, ((maglon+360) mod 360), maglat + 90)
cgeoglon = interpolate(cglon, ((maglon+360) mod 360), maglat + 90)
geoglon = atan(sgeoglon,cgeoglon)/!DTOR
geoglat = interpolate(glat, ((maglon+360) mod 360), maglat + 90)


end
