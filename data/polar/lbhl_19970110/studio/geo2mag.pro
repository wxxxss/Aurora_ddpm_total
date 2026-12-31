PRO geo_2_mag, lat, lon, lat_mag, lon_mag, pole=pole

    ;from code supplied by Dirk Lummerzheim

   if keyword_set(pole) then begin
      lat_p = pole(0)*!dtor
      lon_p = pole(1)*!dtor
   endif else begin
      lat_p=11*!dtor            ; geographic co-latitude of north pole
      lon_p=-70*!dtor           ; geographic longitude (east positive) of pole
   endelse

                                ;convert input values from degrees to radians
   lat_g=(90-lat)*!dtor         ; convert to co-latitude
   lon_g=lon*!dtor
   
                                ;convert to magnetic coords
   lat_mag=acos( cos(lat_p)*cos(lat_g) + $
                 sin(lat_p)*sin(lat_g)*cos(lon_g-lon_p) )
   lon_mag=asin( sin(lat_g)*sin(lon_g-lon_p)/ $
                 sin(lat_mag) )
   
                                ;check for bad values of lon
   i=where(finite(lon_mag) lt 1, ii)
   if ii gt 0 then lon_mag(i)=0
   
                                ;convert back from radians to degrees
   lon_mag=lon_mag/!dtor
   lat_mag=90-lat_mag/!dtor     ; convert from co-latitude
   
                                ;??
   lm=atan( tan(lat_p), cos(lon_g-lon_p) )
   i=where(lat_g gt lm, ii)
   if ii gt 0 then lon_mag(i)=180-lon_mag(i)
   
                                ;??
   lon_mag=360-((lon_mag + 180) mod 360)
   
                                ;shift into range -180 to +180
                                ;ndx=WHERE(lon_mag GT 180)
                                ;lon_mag(ndx) = lon_mag(ndx)-360.
end




