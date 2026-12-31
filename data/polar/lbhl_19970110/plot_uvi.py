"""Common polar rendering for the two independent processing chains."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle
from matplotlib.cm import ScalarMappable
from polar_uvi import OUT, project

plt.rcParams.update({'font.family':'DejaVu Sans','axes.unicode_minus':False})
CM = LinearSegmentedColormap.from_list('aurora',[
    (0,'#000000'), (.035,'#000010'), (.105,'#00008c'), (.18,'#003eff'),
    (.27,'#00d5ff'), (.365,'#86ff87'),(.47,'#fff520'),(.60,'#ff7c00'),
    (.75,'#ff0700'),(1,'#990006')],N=1024)
NORM = Normalize(0,23,clip=True)

def coverage(z):
    # STUDIO includes zeros and one-pass interpolants. Require at least one active pixel.
    active = (z['inv_saved']>0)&(z['raw_img']>1)&(z['lat']>=-90)
    _,n,fill,lat,mlt = project(z['image'],z['lat_mag'],z['mlt'],active)
    return (n>0)&(lat>=60),fill

def draw(ax,z,subtitle):
    ax.set(xlim=(-35,35),ylim=(-35,35),aspect='equal')
    ax.axis('off')
    disc=Circle((0,0),30,color='black',lw=0,zorder=-1)
    ax.add_patch(disc)
    sampled,fill=coverage(z)
    view = np.where(sampled|fill,z['flux'],0)
    # Pixel centers go from -30 through +29.5; origin at array index [60,60].
    pic=ax.imshow(view,cmap=CM,norm=NORM,origin='lower',extent=(-30.25,29.75,-30.25,29.75),
                  interpolation='bilinear',interpolation_stage='data')
    pic.set_clip_path(disc)
    for t in np.arange(12)*np.pi/12:
        x,y=30*np.cos(t),30*np.sin(t)
        ax.plot([-x,x],[-y,y],lw=.57,color='#dfdfdf',alpha=.52)
    for radius in np.arange(2,31,4):
        ax.add_patch(Circle((0,0),radius,fc='none',ec='#dfdfdf',lw=.55,alpha=.58))
    for x,y,s in [(0,32.7,'12'),(32.8,0,'6'),(0,-32.7,'0'),(-32.8,0,'18')]:
        ax.text(x,y,s,ha='center',va='center',fontsize=11)
    ax.set_title(subtitle,fontsize=14,fontweight='bold',pad=8)

def save_single(z,name,title):
    fig=plt.figure(figsize=(5,5.42))
    draw(fig.add_axes([.02,.036,.96,.886]),z,title)
    fig.savefig(OUT/(name+'.png'),dpi=230)
    plt.close(fig)
