PRO init_structures

COMMON STRUCTURES, begep,endep,ft,lb,ii,mop,ps,path,pc,ap

;path = {paths, $
;        PSC: '<postscript output file directory>', $
;        GIF: '<gif output file directory>', $
;        TIF: '<tif output file directory>', $
;        SAV: '<IDL saveset output file directory>', $
;        AUX: '<studio idl source directory', $
;        IMG: '<UVI level-one CDF file directory>', $
;        ORB: '<Polar orbit CDF file directory>', $
;        ATT: '<Polar attitude CDF file directory>', $
;        DSP: '<Polar platform CDF file directory>', $
;        NRT: '<UVI NRT data file directory>'}

data_dir =   'C:\Polar\DATA\'
source_dir = 'C:\Polar\UVI_SOFT\' 

path = {paths, $
        PSC: data_dir+'PSC', $
        GIF: data_dir+'GIF', $
        TIF: data_dir+'TIF', $
        SAV: data_dir+'SAV', $
        AUX: source_dir+'STUDIO', $
        IMG: data_dir+'IMG', $
        ORB: data_dir+'ORB', $
        ATT: data_dir+'ATT', $
        DSP: data_dir+'DSP', $
        NRT: data_dir+'NRT'}

END
