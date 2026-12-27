"""Build the local Kp-in-thirds index. Source GFZ Potsdam, definitive Kp, CC BY 4.0.
https://doi.org/10.5880/Kp.0001 — use the UTC interval start, not the OMNI sample.
"""
import json,urllib.request as u,datetime as d,concurrent.futures as cf
from pathlib import Path
def load(y):
 a=json.load(u.urlopen('https://kp.gfz.de/app/json/?start=%d-01-01T00:00:00Z&end=%d-12-31T23:59:00Z&index=Kp'%(y,y),timeout=30))
 assert set(a['status'])=={'def'} and len(a['Kp'])==len(a['datetime'])==(d.date(y+1,1,1)-d.date(y,1,1)).days*8
 assert all(t==(d.datetime(y,1,1)+d.timedelta(hours=3*i)).strftime('%Y-%m-%dT%H:%M:%SZ') for i,t in enumerate(a['datetime']))
 l=[round(3*x) for x in a['Kp']];print(y,len(l),sum(x>15 for x in l),len({j//8 for j,x in enumerate(l) if x>15}));return str(y),l
a=dict(cf.ThreadPoolExecutor(4).map(load,[1996,1997,2005,2006]))
Path('cache').mkdir(exist_ok=True)
Path('cache/kp_index.json').write_text(json.dumps(a,separators=(',',':')))
