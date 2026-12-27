"""Shared publication layout, labels and physical units."""
from catalog import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,colors
from scipy import ndimage as nd
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.linewidth':.75,'axes.unicode_minus':True,'axes.spines.top':False,'axes.spines.right':False,'xtick.direction':'out','ytick.direction':'out','savefig.dpi':330,'axes.titleweight':'bold'})
ink='#18283c'
unit=r'erg cm$^{-2}$ s$^{-1}$'
names={'polar':'Polar/UVI','ssusi':'DMSP F16/SSUSI'}
result=F/'result_image'
modes=['conditional','unconditional']
def panel(f,x,y,w,h,**kw):
    return f.add_axes([x,y,w,h],**kw)
def save(f,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf']:
        f.savefig(str(path)+'.'+ext,facecolor=f.get_facecolor(),dpi=330)
    print(path,flush=True)
    plt.close(f)
def inputs(k):
    d=C/k
    cases=json.loads((d/'cases.json').read_text())
    return cases,dict(np.load(d/'input.npz'))
def predictions(k):
    d=C/k
    return [dict(np.load(d/(m+'.npz'))) for m in modes]
def label(f,x,y,text,size=11,bold=False,color=ink,ha='center',**kw):
    return f.text(x,y,text,fontsize=size,color=color,weight='bold' if bold else 'normal',ha=ha,va='center',**kw)
def scale(f,box,cmap,norm,ticks,ttl,fg=ink,ext='neither',fs=9):
    ax=panel(f,*box)
    cb=f.colorbar(mpl.cm.ScalarMappable(cmap=cmap,norm=norm),cax=ax,orientation='horizontal',extend=ext,ticks=ticks)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=fg,labelsize=fs,length=2.8,pad=3)
    cb.set_label(ttl,fontsize=fs+1,color=fg,labelpad=3)
    cb.ax.minorticks_off()
    return cb
def periodic(y,i,j):
    # Render linear interpolation only within valid cells. No extension into missing pixels.
    valid=np.isfinite(y)
    def at(z):return nd.map_coordinates(np.pad(z,((0,0),(1,1)),mode='wrap'),[i,j%96+1],order=1,mode='nearest')
    den=at(valid.astype('f'))
    val=at(np.nan_to_num(y))/np.maximum(den,1.e-8)
    support=(i>=0)&(i<=79)&valid[np.rint(i).astype(int).clip(0,79),np.floor(j+.5).astype(int)%96]
    return val,support
