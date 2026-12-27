"""Run from this directory with repository root and paper_image/code on PYTHONPATH."""
from catalog import *
import hashlib,sys
U=Path(__file__).resolve().parent
B=U/'cache'
def read(p):return json.loads(p.read_text())
def write(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False,default=lambda o:o.tolist()))
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4194304),b''):h.update(chunk)
    return h.hexdigest()
years={'polar':1997,'ssusi':2006}
modes=['conditional','unconditional']
seeds=list(range(8711,8716))
def kp(t):
    time=utc(t);start=dt.datetime(time.year,1,1)
    return K[str(time.year)][int((time-start).total_seconds()//10800)]/3
K=read(B/'kp_index.json' if (B/'kp_index.json').exists() else U/'kp_index.json')
def tag(m,seed):return m+('_'+str(seed) if seed!=8711 else '')
def gapcol(c):return (np.arange(32)+int(c*4)-16)%96
def guard(v,rows):
    g=v.copy()
    for j,r in enumerate(rows):
        if r['kind']=='holdout':
            l=gapcol(r['c'])
            g[j][:,[(l[0]-1)%96,(l[-1]+1)%96]]=False
    return g
def check(k):
    d=C/k
    rows=read(d/'cases.json');a=dict(np.load(d/'input.npz'))
    y=a['truth'];v=a['known']
    info=read(F/f'code/records/{k}_cases.json')
    assert rows==info['cases'] and len(rows)==34
    assert np.array_equal(y[3],a['ref'][3])
    assert np.array_equal(a['wind'],sw[[r['id'] for r in rows]])
    for i,r in enumerate(rows):
        assert np.array_equal(a['ref'][i],np.expm1(ov[r['id']]))
        assert match(r['t'])==r['id'] and abs(r['t']-ticks[r['id']])<=150
        z=np.isfinite(y[i])
        if i>=3:z[:,gapcol(r['c'])]=False
        assert np.array_equal(z,v[i])
    st=sorted(r['t'] for r in rows[4:])
    assert len({utc(t).date() for t in st})==(10 if k=='polar' else 30)
    assert all(utc(i).date()!=utc(j).date() or j-i>=5400 for i,j in zip(st,st[1:]))
    for m in modes:
        ref=info['model'][m]
        assert ref['input']==digest(d/'input.npz') and ref['epoch']==70 and (ref['steps'],ref['j'],ref['r'])==(120,10,3)
        for s in seeds:
            p=d/tag(m,s)
            assert read(p.with_suffix('.json'))==dict(ref,seed=s)
            with np.load(p.with_suffix('.npz')) as z:
                assert np.isfinite(z['observed']).all() and np.isfinite(z['prior']).all()
                assert np.array_equal(y[v],z['observed'][v])
    return rows,a
