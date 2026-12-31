;
; function to return 0 if a putative pointer is undefined or not a
; pointer, 1 if it's a pointer, and 2 if it actually points to the
; right type of thing, specified thru the type keyword. 
;
function check_ptr, iptr, type = type

sptr = size(iptr)
if (sptr)[sptr[0]+1] ne 10 then return, 0b
if n_elements(iptr) gt 1 then begin
    message,'can only deal with scalar pointers...not arrays of ' + $
      'pointers...',/continue
    return, 1b
endif


if not defined(type) then return, 1b

if idl_type(type) eq 'string' then begin
    types = $
      ['undefined','byte','integer','long','float','double', $
       'complex','string','structure','double complex','pointer', $
       'object reference']
    which_type = (where(type eq types, nwt))[0]
    if nwt eq 0 then begin
        message,'unknown type: '+type, /continue
        return,1b
    endif
endif else begin
    which_type = type
endelse

sdptr = size(*iptr)
if (sdptr)[sdptr[0]+1] ne which_type then return, 1b

return, 2b
end
