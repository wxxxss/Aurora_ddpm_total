"""Redraw only the eight satellite plates, using the original models' cached outputs."""
from common import *
import earth,maps
from art import plt
def values(a):
    _,_,bz,v,p=a['wind']
    return f"Bz = {bz:+.2f} nT     ·     Vsw = {v:.1f} km/s     ·     Pdyn = {p:.2f} nPa     ·     Kp = {kp(a['t']):.2f}"
def save(fig,path):
    key=path.stem.split('_')[0]
    code=path.parent.name
    if code=='holdout':
        item=rows[maps.case_index[key]]
        fig.texts[0].set_y(.984)
        fig.text(.5,.958,values(item),color='#33495f',fontsize=10,ha='center',va='center')
    elif code=='reconstruction':
        for q,i in zip([0,4],[1,2]):
            # Keep original row order and the actual wind state.
            t=fig.texts[q];t.set_text(('Quiet' if i==1 else 'Strong')+'    ·    '+earth.rowtag(rows[i])+'    ·    '+values(rows[i]))
            t.set_fontsize(10.5)
    else:
        t=fig.texts[2];t.set_text(t.get_text()+'    ·    '+values(rows[0]));t.set_fontsize(8.4)
    fig.savefig(U/'figures'/f'{code}_{path.stem}.png',dpi=240,facecolor=fig.get_facecolor())
    plt.close(fig)
    print(code,path.stem,flush=True)
earth.save=maps.save=save
for k in years:
    rows,_=check(k)
    earth.data(k);earth.recon(k);maps.holdout(k)
