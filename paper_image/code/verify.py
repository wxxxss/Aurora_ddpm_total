"""Check annual checkpoint provenance, direct support, paired runs, and figure exports."""
from catalog import *
from PIL import Image
import hashlib, shutil,zipfile
def digest(f):
    with f.open('rb') as stream:
        return hashlib.sha256(stream.read()).hexdigest()
dst=F/'code/records'
dst.mkdir(exist_ok=True)
for key,year in [('polar',1997),('ssusi',2006)]:
    folder=C/key
    rows=json.loads((folder/'cases.json').read_text())
    u=np.load(folder/'input.npz')
    z=np.load(folder/'profiles.npz')
    ix=int(z['index'])
    assert len(rows)==34 and np.allclose(u['wind'],sw[[r['id'] for r in rows]])
    assert rows[3]['id'] in np.load(A/f'cache/val_{year}.npy')
    for i,r in enumerate(rows):
        assert abs(ticks[r['id']]-r['t'])<=150
        if i!=3:assert utc(r['t']).year==year and Path(r['path']).is_file()
        if i>=4:
            hidden=np.isfinite(u['truth'][i])&~u['known'][i]
            assert hidden[b].sum()>=260
    assert np.array_equal(np.isfinite(z['residual']),np.isfinite(u['truth'][ix])&~u['known'][ix])
    cfg={}
    for mode in ['conditional','unconditional']:
        base=json.loads((folder/(mode+'.json')).read_text())
        assert base['year']==year and base['epoch']==70 and digest(folder/'input.npz')==base['input']
        cfg[mode]=base
        for seed in range(8711,8716):
            stem=mode+('' if seed==8711 else '_'+str(seed))
            assert json.loads((folder/(stem+'.json')).read_text())==dict(base,seed=seed)
            pair=np.load(folder/(stem+'.npz'))
            assert np.isfinite(pair['observed']).all() and np.isfinite(pair['prior']).all()
            v=u['known']
            assert np.array_equal(pair['observed'][v],u['truth'][v])
    assert len((dst/(key+'_paired.csv')).read_text().splitlines())==601
    (dst/(key+'_cases.json')).write_text(json.dumps(dict(holdout_figure_index=ix,model=cfg,cases=rows),indent=2))
    errors=json.loads((dst/(key+'_errors.json')).read_text())
    print(key,ix,'changes',np.round(errors['change_pct'],2),'CI',np.round(errors['change_ci'],2))
files=[]
for p in sorted(F.rglob('*.png')):
    with Image.open(p) as im:
        assert min(im.size)>1500 and im.info['dpi'][0]>329
        im.verify()
    pdf=p.with_suffix('.pdf')
    assert pdf.read_bytes().rstrip().endswith(b'%%EOF')
    files.extend([p,pdf])
for k in ('polar','ssusi'):
    for suffix in ('','_outline','_unconditional','_unconditional_outline'):
        assert F/'result_image'/'reconstruction'/(k+suffix+'.png') in files
assert len(files)==32
(dst/'SHA256SUMS.txt').write_text(''.join(digest(p)+'  '+str(p.relative_to(F))+'\n' for p in files))
print('Verified',len(files),'files')
with zipfile.ZipFile(C/'details.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p in F.rglob('*'):
        if p.is_file() and ('code' in p.relative_to(F).parts or 'holdout' in p.parts or 'contribution' in p.parts or p.name=='README.md'):
            z.write(p,p.relative_to(R))
