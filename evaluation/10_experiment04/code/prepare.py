# 实验 4 样本及掩膜几何
# 方法　在 60° 至 80° 磁纬带内按观测支持筛选不同 MLT 宽度的缺口，固定样本及种子。
# 图件　本程序不单独绘图，关联结果见 figures/exp_geometry/（Exp4_Fig01_Matched_Masks_and_Coverage.png）。
# 来源　paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/code/prepare.py

"""Experiment 4. Run prepare.py before loading any network, from the experiment root."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'paper_modif/Second_revision/Experiment_04_Matched_Mask_Reconstruction/code/prepare.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import sys,json,hashlib,subprocess,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
E=Path(__file__).resolve().parents[1]
D=E.parent/'Model_Diagnostic'
R=E/'results'
sys.path.insert(0,str(D))
import stage1_preflight as a,stage2_sampler_diagnostic as b,stage4_domain_diagnostic as d
from selection_protocol import periodic_mlt_mask
lat,mlt=a.LAT,a.MLT
B=(lat>=60)&(lat<=80)
W=[1,2,4,6,8,12]
H=R/'experiment_metadata.json'
Z=R/'inputs.npz'
C=[a.ROOT/'ckpt'/s/'aurora_diff_best.pth' for s in ['cond','uncond']]
N=[f.with_name('norm_params.pkl') for f in C]
def read(p):return json.loads(p.read_text())
def save(m):
    tmp=H.with_suffix('.new')
    tmp.write_text(json.dumps(m,indent=1,allow_nan=False,default=lambda x:x.item()))
    tmp.replace(H)
def seed(s):return int.from_bytes(hashlib.sha256(('2026:'+s).encode()).digest()[:4],'little')
def cols(c,w):return periodic_mlt_mask(mlt,c,w)
def order(c,w):return (int(c*4)-2*w+np.arange(4*w))%96
def gap(c,w,band=False):return np.outer(B if band else np.ones(80,bool),cols(c,w))
def coverage(S,c,w):return S[B][:,cols(c,w)].mean()
def geometry(S,c,w):
    q=S&gap(c,w,True)
    left,right=[coverage(S,c+i*(w+1)/2,1) for i in [-1,1]]
    ok=S[B][:,order(c,w)].reshape(40,-1,2).all(axis=(0,2))
    z=dict(width=w,n=q.sum(),coverage=coverage(S,c,w),left=left,right=right,
           support=['sparse','unilateral','bilateral'][int(left>=.5)+int(right>=.5)],
           full_bins=ok.sum(),triples=(ok[:-2]&ok[1:-1]&ok[2:]).sum())
    for mode in ['full','band']:
        k=S&~gap(c,w,mode=='band')
        h=dict(n=k.sum(),band_n=k[B].sum(),quadrants=k.reshape(80,4,24).sum(axis=(0,2)).tolist())
        for n in [1,2]:
            if w<n or not k.any():continue
            t=S&gap(c,n,True)
            assert not (k&t).any()
            r,s=np.where(k)
            u,v=np.where(t)
            dist=cKDTree(np.c_[np.tile(r,3),np.r_[s-96,s,s+96]]).query(np.c_[u,v])[0]
            def xyz(i,j):
                x,y=np.deg2rad(lat[i]),np.deg2rad(mlt[j]*15)
                return np.c_[np.cos(x)*np.cos(y),np.cos(x)*np.sin(y),np.sin(x)]
            angle=np.rad2deg(2*np.arcsin(cKDTree(xyz(r,s)).query(xyz(u,v))[0]/2))
            for l,ds in [('index',dist),('deg',angle)]:
                h[l+str(n)]=[ds.mean(),np.median(ds),np.quantile(ds,.9)]
        z[mode]=h
    z['core_ok']=z['full']['n']>=20
    z['all_ok']=z['core_ok'] and z['coverage']>=.5 and z['n']>=20
    return z
def select(case,S):
    candidates=np.arange(0,24,.5)
    cv=np.array([coverage(S,c,2) for c in candidates])
    rng=np.random.default_rng(seed(case))
    ii=rng.permutation(len(cv))
    pool=[i for cut in [1.,.9] for i in ii if cv[i]>=cut]
    z=dict(strict=(cv==1).sum(),relaxed=(cv>=.9).sum(),candidate_coverage=cv.tolist(),
           candidates_by_width=[sum(int(coverage(S,c,w)>=.5 and (S&~gap(c,w)).sum()>=20) for c in candidates) for w in W])
    if not pool:return dict(z,tier='excluded')
    c=candidates[pool[0]]
    return dict(z,center=c,tier='strict' if cv[pool[0]]==1 else 'relaxed',
                cores=[coverage(S,c,t) for t in [1,2,4]],widths=[geometry(S,c,w) for w in W])
def prepare():
    assert not H.exists()
    paths=[D/'results'/f'stage{i}_summary.json' for i in range(1,5)]
    sh=[a.sha(p) for p in paths]
    assert sh==[d.STAGE1_SHA,'28511390c375edd2eb59504d6d1a895d1d1a4a7641def13f792e7fd1904883ae',d.STAGE3_SHA,'2dfc1bb291a3f16d7efb415897d6e97e970a425ae84fe59db380786b1dacfe35']
    s,t,u,v=map(read,paths)
    assert s['static_gate_pass'] and all(x['status']=='complete' for x in (t,u,v))
    assert [a.sha(p) for p in C]==list(a.EXPECTED_CKPT.values())
    assert [a.sha(p) for p in N]==[x['identity']['sha256'] for x in s['normalizers'].values()]
    m=dict(start=time.time(),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      stage_sha=sh,checkpoints=s['checkpoints'],normalizers=s['normalizers'],cases=[],years={},widths=W,
      historical_seconds=np.mean([x['runtime_s'] for x in t['rows'] if x['arm']=='A0_legacy']),
      schedule=t['rows'][0]['schedule'],sampling=[300,1,10,10],rule='Seed 2026:case SHA256 low first 4 bytes LE PCG64, 0.5h step, left closed right open, prefer 100% core2 else >=90%, known>=20, all coverage>=50% n>=20. Same seed per orbit for all draws.',
      scoring='core1 primary intensity, core2 primary morphology, full 4h sensitivity, supported gap separate. Fully observed two-column bins for morphology, positive total, contiguous triples, single interior arc at 0.2. Cosine area, thresholds .2 .5 1. Year-stratified paired bootstrap 5000.',
      case_rule='Among 8/6 h eligible gaps maximize number of complete contiguous 3-bin windows with reference >=0.2 in each, then full bins, width, coverage, earliest index. Profile strongest integrated complete bin.')
    old=b.load_legacy()
    norm=a.load_norm(N[0])[0]
    data=[]; choices=[]; jobs=[]
    for y,prep,ref in [(2005,a.BATCH/'independent_cases',a.BATCH/'benchmarks/random_primary'),(2006,a.CROSS/'real_2006_01_omni_qualified_inputs',a.CROSS/'real_2006_01_benchmark')]:
        q=s['cohorts'][str(y)]
        op=a.DATA/'omni_real_data/omni_5min'/str(y)/('omni_%s0101_5min'%y+('_gap_preserving' if y==2006 else '')+'.npy')
        vp=a.DATA/'generated_aurora_data'/f'{y}_omni_aurora'/f'aurora_img_{y}0101.npy'
        ref=ref/'metrics_per_holdout.csv'
        assert [a.sha(p) for p in (prep/'manifest.json',ref,op)]==[q[k]['sha256'] for k in ('manifest','reference_csv','omni')]
        omni=np.load(op,allow_pickle=True)
        cube=np.load(vp,mmap_mode='r')
        ids=[r['case_id'] for r in read(prep/'manifest.json')['cases']]
        refs,_=a.read_refs(ref,ids)
        assert len(ids)==len(set(ids))==12
        scores={k:np.mean([r['rmse'][k] for r in v['rows'] if r['year']==y]) for k in d.METHODS}
        m['years'][y]=dict(history=scores,**{k:q[k] for k in ('manifest','reference_csv','omni','ovation')})
        print(y,scores)
        for case in ids:
            i=len(data)
            r=next(x for x in q['cases'] if x['case']==case)
            assert all(a.sha(prep/case/(case+tail))==r[k] for tail,k in [('_swath_case.npz','npz_sha256'),('_metadata.json','metadata_sha256')])
            f,j=old.load_case(prep,case)
            Y=f['flux_grid'].astype('f');S=f['obs_mask'].astype(bool)
            assert np.array_equal(S,f['count_grid']>0) and np.array_equal(S,np.isfinite(Y)) and (Y[S]>=0).all()
            assert np.allclose(f['mlat_1d'],lat,rtol=0,atol=1e-6) and np.allclose(f['mlt_1d'],mlt,rtol=0,atol=1e-6)
            st,en=[old.as_datetime(j['acquisition_'+k]) for k in ('start','end')]
            O,l,h=old.ovation_interval_mean(cube,old.ovation_start_from_path(vp),st,en)
            digest=hashlib.sha256(O.tobytes()).hexdigest()
            assert digest==next(x['ovation_map_sha256'] for x in v['domain_cases'] if x['case']==case) and [l,h]==r['ovation_frames']
            raw=old.interval_mean_solar(omni,st,en)
            solar=old.normalize_solar(raw,norm)
            info=dict(case=case,year=y,start=str(st),end=str(en),frames=[l,h],ova_sha=digest,zeros=(Y[S]==0).sum(),solar=raw.tolist(),seed=seed('draw:'+case),npz_sha=r['npz_sha256'],meta_sha=r['metadata_sha256'],**select(case,S))
            m['cases'].append(info)
            if i==0:
                target,k=a.select_fixed(Y,S,1.,refs[case,1.,1])
                assert a.mask_sha(target)==r['holdouts'][0]['target_sha256']
                m['test']=next(x['rmse'] for x in v['rows'] if x['case']==case and x['width_h']==1)
            c=info.get('center',0.)
            G=np.array([gap(c,w) for w in W])
            K=S&~G;Q=S&G&B[:,None]
            assert (G[:-1]<=G[1:]).all() and not (K&Q).any()
            data.append((Y,S,O,raw,solar,G,K,Q))
            print(case,info['strict'],info['relaxed'],info.get('center'),info.get('cores'))
            for z in info.get('widths',[]):
                w=z['width']
                if z['core_ok']:
                    jobs.extend((i,w,g) for g in ['A1','A2','A3'])
                if w>=4 and z['band']['n']>=20:jobs.append((i,w,'band'))
                if z['all_ok']:
                    block=Y[B][:,order(c,w)].reshape(40,-1,2)
                    active=np.isfinite(block).all((0,2))&(block.max((0,2))>=.2)
                    n=int((active[:-2]&active[1:-1]&active[2:]).sum())
                    if n:choices.append((w in (6,8),n,z['full_bins'],w,z['coverage'],-i))
    best=max(choices)
    m.update(figure=[-best[-1],best[3]],jobs=jobs,draws=sum(1+(g!='band') for i,w,g in jobs))
    np.savez_compressed(Z,**dict(zip('Y S O raw solar G K Q'.split(),map(np.stack,zip(*data)))),lat=lat,mlt=mlt,historical_target=target)
    m['input_sha']=a.sha(Z)
    m['frozen']=time.time()
    save(m)
    print('Frozen',m['input_sha'],m['figure'],m['draws'],m['historical_seconds'],m['schedule'])
    for w in W:
        rows=[r for c in m['cases'] for r in c.get('widths',[]) if r['width']==w]
        print(w,sum(r['core_ok'] for r in rows),sum(r['all_ok'] for r in rows),np.mean([r['coverage'] for r in rows]))
if __name__=='__main__':prepare()
