; INI.PRO

; Purpose: Script to run STUDIO

;source_directory = '/usr/local/tideuvi/uvi/idl/studio/'
source_directory = 'C:\Polar\UVI_SOFT\STUDIO\'

CD, source_directory, CURRENT = old_directory

; compile utilities
.run defined
.run undefine
.run white
.run tvimage
.run vector_util
.run check_ptr

; compile routines
.run init_structures
.run alltopix
.run geo2apex
.run geo2mag
.run mag2geo
.run ratopix
.run interp_angles
.run read_psl
.run get_sza
.run ic_gci_transf
.run ptg
.run subsol
.run uvilook
.run smooth_image
.run cleen_image
.run dh_to_hmsm
.run userinfo
.run load_files
.run studio

CD, old_directory

; execute main program
init_structures
studio

