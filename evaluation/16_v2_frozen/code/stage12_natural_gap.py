#!/usr/bin/env python3
# 真实条带与自然缺口部署
# 方法　冻结权重，在 SSUSI 和 Polar 代理掩膜上对照重建、接缝和已知区一致性，缺口内没有真实标签。
# 图件　归档图见 figures/v2polar/（Polar_Figure4_proxy.png, Polar_Figure5_proxy.png）、figures/v2ssusi/（F16_2008001T145219_REV21696.png 等 20 张）。
# 来源　aurora_v2/scripts/stage12_natural_gap.py

"""Stage 12: frozen natural-gap deployment, SSUSI and Polar. No training/refit."""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/stage12_natural_gap.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
import sys
import time
import traceback
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAT = np.linspace(50., 90., 80)
MLT = np.arange(96)*.25
SHAPE = (80, 96)
FROZEN = {"steps":10, "draws":64, "diffusion_calibration":[0.,1.,-.05],
          "iid_calibration":[0.,1.,.05], "point_lambda":1.}

def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_private_manifest(path):
    """Load the separately delivered frozen identities; never infer expected hashes from input files."""
    require(path is not None, "Set AURORA_STAGE12_MANIFEST or pass --private-manifest")
    m=json.loads(path.read_text())
    require(m["schema_version"]==1, "Unsupported private manifest version")
    def valid_hash(h):
        return isinstance(h,str) and re.fullmatch(r"[0-9a-f]{64}",h) is not None
    require(all(valid_hash(m[k]) for k in ("S10_SHA","V1_SHA","NORM_SHA")), "Invalid frozen hash")
    case_sha=m["CASE_SHA"]
    require(isinstance(case_sha,dict) and len(case_sha)==20 and
            sum(k.startswith("2008/") for k in case_sha)==12 and
            sum(k.startswith("2016/") for k in case_sha)==8 and
            all(valid_hash(h) and re.fullmatch(r"(2008|2016)/[^/]+\.npz",k)
                for k,h in case_sha.items()), "Invalid frozen SSUSI case manifest")
    pc=m["POLAR_CASES"]
    require(len(pc)==2 and len({x[0] for x in pc})==2 and len({x[1] for x in pc})==2 and
            all(len(x)==3 and isinstance(x[0],str) and re.fullmatch(r"[A-Za-z0-9_]+",x[0]) and
                isinstance(x[1],str) and isinstance(x[2],int) and 0<x[2]<80*96 for x in pc),
            "Invalid frozen Polar manifest")
    require(all(isinstance(m[k],str) and m[k].strip() for k in ("data_root","omni_root")),
            "Missing private source paths")
    return m


def sha(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    require(Path(path).is_file(), f"Missing: {path}")
    actual = sha(path)
    require(actual == expected, f"Fingerprint differs: {path} (got {actual})")
    return actual


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    tmp.replace(path)


def grid_check(lat, mlt):
    require(np.shape(lat)==(80,) and np.shape(mlt)==(96,)
            and np.allclose(lat,LAT,rtol=0,atol=1e-5) and np.allclose(mlt,MLT,rtol=0,atol=1e-5),
            "Expected MLAT ascending 50..90, MLT 0..23.75 h")


def bool_mask(a):
    a=np.asarray(a)
    require(a.shape==SHAPE and a.dtype.kind in "bui" and np.isin(a,[0,1]).all(),"Invalid binary mask")
    return a.astype(bool)


def observation(flux, mask):
    s=bool_mask(mask)
    f=np.asarray(flux,dtype=np.float64)
    require(f.shape==SHAPE and s.any() and (~s).any(),"Empty observations/gaps or wrong shape")
    require(np.isfinite(f[s]).all() and (f[s]>=0).all(),"Invalid measured flux")
    return np.where(s,f,np.nan),s


def load_ssusi(root, manifest):
    report_path=root/"stage10_summary.json"
    verify(report_path,manifest["S10_SHA"])
    report=json.loads(report_path.read_text())
    require(report["status"]=="frozen_test_complete" and report["frozen"]==FROZEN
            and report["reserve_2009_opened"] is False,"Stage 10 gate")
    cases=[]
    for year,n in (("2008",12),("2016",8)):
        ids=report["results"][year]["illustrative_cases"]
        by_id={r["case"]:r for r in report["corpus"][year]["selection"]}
        require(len(ids)==len(set(ids))==n,"Unexpected fixed cohort")
        require(len({by_id[c]["month"] for c in ids})==n,"Not one case per month")
        for c in sorted(ids):
            rec=by_id[c]
            rel=f"{year}/{c}.npz"
            path=root/rel
            digest=verify(path,manifest["CASE_SHA"][rel])
            if year=="2016":
                require(digest==report["inherited_2016"]["artifact_sha256"][path.name],"Inherited hash mismatch")
            with np.load(path,allow_pickle=False) as z:
                grid_check(z["mlat"],z["mlt"])
                k,q=bool_mask(z["known"]),bool_mask(z["query"])
                require(not (k&q).any() and int(q.sum())==rec["target_pixels"][2],"Stage 10 4h mask mismatch")
                s=k|q
                require(int(s.sum())==rec["support_pixels"] and np.isnan(z["truth"][~s]).all(),"Stage 10 support mismatch")
                g,s=observation(z["truth"],s)
            cases.append(dict(case=c,sensor="SSUSI",mode="natural_qc_support",year=year,
                              start=rec["start"],end=rec["end"],source=str(path),source_sha256=digest,
                              original_edr_sha256=rec["source_sha256"],flux=g,known=s,
                              restored_artificial_pixels=int(q.sum())))
    require(len(cases)==len(manifest["CASE_SHA"])==20,"Fixed-case manifest mismatch")
    return cases


def exact_index(utc, timestamp):
    t=np.asarray(utc,dtype="datetime64[ns]").reshape(-1)
    idx=np.flatnonzero(t==np.datetime64(timestamp,"ns"))
    require(len(idx)==1,f"Expected exact unique Polar time: {timestamp}; found {len(idx)}")
    return int(idx[0])


def legacy_solar(row):
    if not all(k in row.dtype.names for k in ("Bx","By","Bz","V","P")):
        return None
    try:
        values=[float(np.asarray(row[k]).reshape(-1)[0]) for k in ("Bx","By","Bz","V","P")]
        return values if valid_solar(np.asarray(values)) else None
    except (ValueError,TypeError,IndexError):
        return None


def valid_solar(z):
    z=np.asarray(z)
    return (z.shape[-1:]==(5,) and bool(np.isfinite(z).all())
            and bool((z>=np.array([-1000,-1000,-1000,0,0])).all())
            and bool((z<=np.array([1000,1000,1000,3000,1000])).all())
            and bool((z[...,3]>0).all()))


def load_polar(path, native_npz, provenance, manifest):
    cases=[]
    if native_npz:
        require(provenance is not None and provenance.strip(),"Supply documented true coverage provenance")
        # Portable, non-pickle format: coordinate arrays and original, non-thresholded coverage.
        digest=sha(native_npz)
        with np.load(native_npz,allow_pickle=False) as z:
            grid_check(z["mlat"],z["mlt"])
            require(z["flux"].shape==z["observed"].shape and z["flux"].ndim==3
                    and z["flux"].shape[1:]==SHAPE and len(z["utc"])==len(z["flux"]),"Native Polar file shape")
            for ident,ts,_ in manifest["POLAR_CASES"]:
                i=exact_index(z["utc"],ts)
                g,s=observation(z["flux"][i],z["observed"][i])
                sv=None
                if "solar" in z:
                    require(z["solar"].shape==(len(z["utc"]),5),"Native Polar solar shape")
                    sv=z["solar"][i].tolist() if valid_solar(z["solar"][i]) else None
                cases.append(dict(case=f"Polar_{ident}_native",sensor="Polar",mode="native_coverage_user_supplied",
                                  start=ts,end=ts,year="1996",source=str(native_npz),source_sha256=digest,
                                  mask_provenance=provenance,flux=g,known=s,legacy_solar=sv))
        return cases
    # This is the trusted historical local processed archive used by repaired_polar.py.
    # No assertion that finite/nonzero/thresholded cells are native UVI coverage.
    require(path.is_file(),f"Polar archive missing: {path}")
    digest=sha(path)
    archive=np.load(path,allow_pickle=True)
    require(archive.dtype.names and {"utc","aurora_image"}<=set(archive.dtype.names),"Unexpected Polar archive")
    for ident,ts,n in manifest["POLAR_CASES"]:
        i=exact_index(archive["utc"],ts)
        image=np.asarray(archive[i]["aurora_image"],dtype=np.float32).squeeze()
        require(image.shape==SHAPE,"Historical Polar grid shape")
        s=np.isfinite(image)&(image>=1.)
        require(int(s.sum())==n,f"Historical constraint count changed: {ident}: {int(s.sum())} != {n}")
        g,s=observation(image,s)
        cases.append(dict(case=f"Polar_{ident}_proxy",sensor="Polar",mode="historical_threshold_proxy_NOT_native_coverage",
                          archive_fields=list(archive.dtype.names),start=ts,end=ts,year="1996",source=str(path),source_sha256=digest,
                          mask_provenance="Historical processed flux >= 1 erg cm^-2 s^-1; not instrument coverage",
                          grid_assumption="Native historical coordinate arrays not verified; 80x96 indexed on canonical model grid",
                          flux=g,known=s,processed_image=np.where(np.isfinite(image)&(image>=0),image,np.nan),
                          legacy_solar=legacy_solar(archive[i])))
    return cases


def overlay(pred, flux, known):
    pred=np.asarray(pred,dtype=np.float64)
    require(pred.shape==SHAPE and np.isfinite(pred[~known]).all() and (pred[~known]>=0).all(),
            "Nonfinite/negative/invalid gap prediction")
    full=np.where(known,flux,pred)
    require(np.array_equal(full[known],flux[known]) and np.isfinite(full).all(),"Observation overlay failed")
    return full


def solar_for(case,p,root,cache):
    # Concatenate month grids for boundary-spanning SSUSI acquisitions.
    ta,tb=(datetime.fromisoformat(case[k]) for k in ("start","end"))
    months=sorted({(ta.year,ta.month),(tb.year,tb.month)})
    data=[]
    for y,m in months:
        if (y,m) not in cache:
            cache[(y,m)]=p.raw_omni(root,y,m)
        data.append(cache[(y,m)])
    ticks=np.concatenate([r[0] for r in data])
    values=np.concatenate([r[1] for r in data],axis=0)
    a,b=[int(np.datetime64(t,"s").astype(np.int64)) for t in (ta,tb)]
    wanted=np.arange(((a+299)//300)*300,(b//300)*300+1,300,dtype=np.int64)
    idx=np.searchsorted(ticks,wanted)
    exact=(len(wanted)>=(1 if case["sensor"]=="Polar" else 2) and
           (idx<len(ticks)).all() and np.array_equal(ticks[idx],wanted))
    if exact and valid_solar(values[idx]):
        z=values[idx].astype(np.float64)
        return z,dict(source="raw OMNI HRO2 5min",raw_months=[r[2] for r in data],ticks=len(z),mean=z.mean(0).tolist())
    if case["sensor"]=="Polar" and case.get("legacy_solar") is not None:
        z=np.asarray(case["legacy_solar"],dtype=np.float64)[None]
        return z,dict(source="Polar embedded processed solar (same UTC; raw CDF unavailable/invalid)",
                      raw_months=[r[2] for r in data],ticks=1,mean=z[0].tolist())
    return None,dict(source="unavailable",raw_months=[r[2] for r in data],
                     reason="Missing/invalid exact OMNI ticks; no interpolation or fabricated input")


def ovation(case,z,models,qc,repair):
    ta,tb=(datetime.fromisoformat(case[k]) for k in ("start","end"))
    midpoint=ta+(tb-ta)/2
    ec=float(qc.newell(z).mean())
    la,lt,fd=models[0].get_flux_for_time(midpoint,ec)
    la2,lt2,fm=models[1].get_flux_for_time(midpoint,ec)
    require(np.array_equal(la,la2) and np.array_equal(lt,lt2),"OVATION components grid mismatch")
    g,seam,neg=repair.regrid_rows(la,lt,np.asarray(fd)+np.asarray(fm))
    require(np.isfinite(g).all() and (g>=0).all(),"OVATION prior invalid")
    return g,dict(Ec_mean=ec,midpoint=midpoint.isoformat(),seam_max_abs_before_merge=seam,
                  negative_cells_clamped=neg,policy="diffuse + mono electron energy flux; midpoint, mean instantaneous Newell Ec")


def stats(a,s):
    z=np.asarray(a)[s]
    require(len(z) and np.isfinite(z).all(),"Invalid descriptive region")
    return dict(mean=float(z.mean()),median=float(np.median(z)),p95=float(np.quantile(z,.95)),
                max=float(z.max()),fraction_ge_1=float((z>=1).mean()),fraction_zero=float((z==0).mean()))


def boundary_jump(a,s):
    # Adjacent known/gap pixel absolute differences; not accuracy or necessarily desirable to minimize.
    dlat=np.abs(a[1:]-a[:-1])[s[1:]!=s[:-1]]
    dmlt=np.abs(np.roll(a,-1,axis=1)-a)[np.roll(s,-1,axis=1)!=s]
    v=np.concatenate((dlat,dmlt))
    return float(v.mean()) if len(v) else None


def diagnostics(arrays,flux,s):
    u=~s
    out={"gap_truth_available":False,"gap_RMSE":None,"gap_MAE":None,"gap_CRPS":None,"gap_coverage80":None,
         "observed_pixels":int(s.sum()),"gap_pixels":int(u.sum()),"observed_fraction":float(s.mean()),
         "gap_distribution":{},"boundary_mean_abs_jump":{},"known_overlay_max_abs_error":{},"gap_pairwise_mean_abs_difference":{}}
    full_names=[k for k in ("ovation","v1","c1","v2_point","v2_probability_mean") if k in arrays]
    for k in full_names:
        a=arrays[k]
        out["gap_distribution"][k]=stats(a,u)
        out["boundary_mean_abs_jump"][k]=boundary_jump(a,s)
        if k!="ovation":
            out["known_overlay_max_abs_error"][k]=float(np.max(np.abs(a[s]-flux[s])))
    if "ovation" in arrays:
        out["ovation_raw_known_MAE"]=float(np.mean(np.abs(arrays["ovation"][s]-flux[s])))
        out["ovation_raw_known_RMSE"]=float(np.sqrt(np.mean((arrays["ovation"][s]-flux[s])**2)))
    if "ovation_overlay" in arrays:
        out["known_overlay_max_abs_error"]["ovation_overlay"]=float(np.max(np.abs(arrays["ovation_overlay"][s]-flux[s])))
    for i,a in enumerate(full_names):
        for b in full_names[i+1:]:
            out["gap_pairwise_mean_abs_difference"][a+"__"+b]=float(np.abs(arrays[a][u]-arrays[b][u]).mean())
    if "lower80" in arrays and "upper80" in arrays:
        out["gap_mean_interval_width80"]=float(np.mean((arrays["upper80"]-arrays["lower80"])[u]))
    return out


def plot_case(path,case,arrays):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm
    flux,s=case["flux"],case["known"]
    u=~s
    cmap=plt.get_cmap("turbo").copy();cmap.set_bad("#e3e6eb")
    raw=case.get("processed_image",flux)
    width=arrays.get("upper80",np.full(SHAPE,np.nan))-arrays.get("lower80",np.full(SHAPE,np.nan))
    first = [("Processed Polar map",raw),("Actual threshold constraints",flux),("OVATION alone",arrays.get("ovation"))] if "processed_image" in case else [("Original valid observations = input",flux),("OVATION alone",arrays.get("ovation")),("OVATION + observed",arrays.get("ovation_overlay"))]
    panels=first+[
            ("V1 · conditional DDPM",arrays.get("v1")),("C1 · direct U-Net",arrays.get("c1")),
            ("V2 · raw ensemble mean",arrays.get("v2_point")),
            ("V2 · calibrated mean",arrays.get("v2_probability_mean")),
            ("V2 · 80% interval width",width)]
    vmax=max([1.]+[float(np.nanmax(v)) for _,v in panels[:-1] if v is not None and np.isfinite(v).any()])
    wmax=max(1.,float(np.nanmax(width))) if np.isfinite(width).any() else 1.
    norm=PowerNorm(.5,vmin=0,vmax=vmax);wnorm=PowerNorm(.5,vmin=0,vmax=wmax)
    fig,axes=plt.subplots(2,4,figsize=(15,8.5),subplot_kw={"projection":"polar"},layout="constrained")
    theta=(np.arange(97)-.5)*2*np.pi/96
    r=90-LAT
    re=np.r_[min(40.,r[0]+(r[0]-r[1])/2),(r[:-1]+r[1:])/2,0.]
    theta_c=MLT*2*np.pi/24
    for i,((title,val),ax) in enumerate(zip(panels,axes.flat)):
        ax.set_title(title,fontsize=10,pad=14)
        ax.set_theta_zero_location("S");ax.set_theta_direction(1)
        ax.set_xticks(np.arange(4)*np.pi/2,["00","06","12","18"])
        ax.set_yticks([10,20,30,40],["80","70","60","50"],fontsize=7)
        ax.set_ylim(0,40);ax.set_rlabel_position(45)
        if val is not None and np.isfinite(val).any():
            ax.pcolormesh(theta,re,np.ma.masked_invalid(val),cmap=cmap,norm=wnorm if i==7 else norm,shading="flat")
            if i>=(2 if "processed_image" in case else 1) and s.any() and u.any():
                ax.contour(np.r_[theta_c,2*np.pi],r,np.c_[s,s[:,0]].astype(float),levels=[.5],
                           colors="#ffffff",linewidths=.65,linestyles="--")
        else:
            ax.text(.5,.5,"Unavailable",transform=ax.transAxes,ha="center",va="center")
        ax.grid(True,alpha=.2)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=list(axes.flat)[:-1],
                 shrink=.68,location="bottom",label="Electron energy flux [erg cm⁻² s⁻¹] · shared scale")
    fig.colorbar(plt.cm.ScalarMappable(norm=wnorm,cmap=cmap),ax=axes.flat[-1],shrink=.85,
                 location="bottom",label="Interval width [same units]")
    marker="HISTORICAL THRESHOLD PROXY — NOT native coverage" if "proxy" in case["mode"] else "Original QC/native valid-observation gaps"
    fig.suptitle(f'{case["case"]}   |   {case["start"]} UTC\n{marker} · known {s.mean():.1%} · white dashed: known/gap boundary · no gap truth',
                 fontsize=12)
    fig.savefig(path,dpi=180,bbox_inches="tight")
    plt.close(fig)


def self_test():
    # No model loading; tests mask recovery, zeros, NaN semantics, overlays, diagnostics, plot.
    import tempfile
    g=np.full(SHAPE,np.nan);s=np.zeros(SHAPE,bool);s[:,12:40]=True;g[s]=0.;g[30,20]=2.
    k=s.copy();k[:,20:24]=False;q=s&~k
    f,known=observation(g,k|q)
    assert np.array_equal(known,s) and f[30,20]==2 and f[0,12]==0 and np.isnan(f[~s]).all()
    pred=overlay(np.ones(SHAPE),f,known);assert np.array_equal(pred[s],f[s]) and (pred[~s]==1).all()
    a={"ovation":np.ones(SHAPE),"ovation_overlay":pred,"v1":pred,"c1":pred,"v2_point":pred,
       "v2_probability_mean":pred,"lower80":np.where(s,np.nan,0.),"upper80":np.where(s,np.nan,2.)}
    d=diagnostics(a,f,s)
    assert d["gap_RMSE"] is None and d["known_overlay_max_abs_error"]["v1"]==0 and d["gap_mean_interval_width80"]==2
    assert valid_solar(np.array([[0.,1.,-2.,400.,1.]])) and not valid_solar(np.array([0.,1.,-2.,0.,1.]))
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"test.png";plot_case(p,dict(case="test",start="2008-01-01T00:00:00",flux=f,known=s,mode="natural"),a)
        assert p.stat().st_size>1000
    print("Stage12 mask/overlay/diagnostics/plot self-test PASS")

def frozen_setup(args,report,load_weights,manifest):
    sys.path.insert(0,str(ROOT))
    import torch
    import stage5b_prepare as p
    import stage6a_direct as b
    import stage6a_train_expanded as exp
    import stage9_diffusion as d
    import stage9_calibrate as cal
    import stage10_frozen_test as s10
    import stage5b_full as qc
    import stage5b_repair_prior as repair
    import corpus_identity as ident
    from auroramaps import ovation as ao
    sys.path.insert(0,str(ROOT/"paper_modif/First_revision/R2-1_R2-3"))
    import ssusi_heldout_benchmark as v1
    s7=args.stage7_result; s9=args.stage9_result; cr=args.cal_result
    base_ckpt=s7.parent/"C1/best_structure.pth"; ckpt=s9.parent/"best.pth"
    report["fingerprints"]={name:verify(path,h) for name,path,h in (
        ("stage7_report",s7,d.S7_SHA),("stage9_report",s9,cal.REPORT_SHA),
        ("calibration_report",cr,s10.CAL_SHA),("C1",base_ckpt,d.BASE_CKPT),("V2",ckpt,cal.BEST_SHA),
        ("V1",args.v1_checkpoint,manifest["V1_SHA"]),("V1_norm",args.v1_norm,manifest["NORM_SHA"]),
        ("OVATION_coefficients",qc.PREMODEL,repair.COEFF_SHA),
        ("OVATION_implementation",Path(ao.__file__),repair.OVATION_SHA))}
    review=json.loads(cr.read_text()); src=json.loads(s9.read_text())
    require(review["status"]=="sampling_calibration_complete" and not review["errors"]
            and review["reserved_years_opened"] is False and review["selected_config"]==FROZEN and not review["smoke"],
            "Frozen calibration gate")
    require(src["status"]=="diffusion_training_complete" and src["reserved_years_opened"] is False and not src["errors"],
            "Frozen Stage 9 gate")
    verify(Path(cal.__file__),review["script_sha256"])
    verify(Path(d.__file__),src["config"]["script_sha256"])
    for mod in (p,b,exp,ident):
        verify(Path(mod.__file__),src["config"]["helpers"][mod.__name__])
    for rel,digest in s10.PREP_BLOBS.items():
        require(s10.git_blob(p.ROOT/rel)==digest,"Frozen QC source changed: "+rel)
    report["inference_sources"]={mod.__name__:sha(Path(mod.__file__)) for mod in (p,b,d,cal,qc,repair,v1,ao)}
    report["V1_sampler"]={"steps":v1.NUM_INFERENCE_STEPS,"n_sample":v1.N_SAMPLE,
                          "jump_length":v1.JUMP_LENGTH,"jump_repeats":v1.JUMP_REPEATS,
                          "normalization":"authenticated training normalization, no fit"}
    require((v1.NUM_INFERENCE_STEPS,v1.N_SAMPLE,v1.JUMP_LENGTH,v1.JUMP_REPEATS)==(300,1,10,10),"V1 sampler changed")
    ctx=dict(p=p,b=b,d=d,cal=cal,qc=qc,repair=repair,v1=v1,torch=torch)
    if not load_weights:
        return ctx
    torch.set_num_threads(4)
    if args.device.startswith("npu"):
        import torch_npu
        torch.npu.set_device(args.device)
    elif args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    device=torch.device(args.device)
    state=torch.load(ckpt,map_location="cpu",weights_only=True)
    scale=state["residual_scale"]
    require(scale==src["calibration"]["scale"]==review["residual_scale"]
            and state["base_checkpoint_sha256"]==d.BASE_CKPT and torch.equal(state["alpha_bar"],d.schedule())
            and state["index"]==30,"Frozen checkpoint metadata differs")
    model=d.Denoiser().to(device);model.load_state_dict(state["model"],strict=True)
    model.eval().requires_grad_(False)
    base=b.UNet().to(device);base.load_state_dict(torch.load(base_ckpt,map_location="cpu",weights_only=True)["model"],strict=True)
    base.eval().requires_grad_(False)
    ctx.update(device=device,model=model,base=base,a=state["alpha_bar"].to(device),scale=scale)
    del state
    vm=v1.build_conditional_model(args.v1_checkpoint,device)
    vm.eval().requires_grad_(False)
    norm=v1.load_pickle(args.v1_norm)
    ctx.update(vm=vm,norm=norm,models=(ao.FluxEstimator("diff","electron energy flux"),
                                       ao.FluxEstimator("mono","electron energy flux")))
    report["residual_scale"]=float(scale)
    return ctx


def predict_v2(case,ctx,steps,draws,arrays):
    t=ctx["torch"];device=ctx["device"];d=ctx["d"];b=ctx["b"];cal=ctx["cal"]
    f,s=case["flux"],case["known"];u=~s
    # No withheld values ever enter the tensor.
    g=t.as_tensor(np.where(s,f,0),dtype=t.float32,device=device)[None,None]
    k=t.as_tensor(s,device=device)[None,None];q=~k
    coord=t.as_tensor(b.COORDS,device=device,dtype=g.dtype)[None]
    x=t.cat((t.log1p(g),k.to(g.dtype),coord),1)
    with t.no_grad():
        mu=ctx["base"](x)
        c=t.expm1(mu).detach().cpu().numpy()[0,0]
        arrays["c1"]=overlay(c,f,s)
        members=[]
        for j in range(draws):
            seed=d.stable_seed("stage12",case["case"],j)
            noise=t.randn(q.shape,generator=t.Generator().manual_seed(seed),dtype=t.float32).to(device)
            y=d.sample(ctx["model"],x,mu,q,noise,ctx["a"],ctx["scale"],steps).detach().cpu().numpy()[0,0]
            require(np.isfinite(y[u]).all() and (y[u]>=0).all(),"Invalid V2 member")
            members.append(np.where(u,y,0.))
        raw=np.stack(members).astype(np.float64)
        c1=np.where(u,arrays["c1"],0.)
        prob=cal.transform(raw,c1,u,FROZEN["diffusion_calibration"])
    arrays["v2_point"]=overlay(raw.mean(0),f,s)
    arrays["v2_probability_mean"]=overlay(prob.mean(0),f,s)
    lo,hi=np.quantile(prob,[.1,.9],axis=0)
    arrays["lower80"]=np.where(u,lo,np.nan)
    arrays["upper80"]=np.where(u,hi,np.nan)
    arrays["members_raw"]=np.stack([overlay(v,f,s) for v in raw[:4]])
    arrays["members_calibrated"]=np.stack([overlay(v,f,s) for v in prob[:4]])


def process_case(case,ctx,solar,steps,draws,output):
    rec={k:v for k,v in case.items() if k not in ("flux","known","processed_image","legacy_solar")}
    f,s=case["flux"],case["known"]
    arrays={};errors={};t0=time.perf_counter()
    if solar is not None:
        try:
            prior,info=ovation(case,solar,ctx["models"],ctx["qc"],ctx["repair"])
            arrays["ovation"]=prior
            arrays["ovation_overlay"]=overlay(prior,f,s)
            rec["ovation_detail"]=info
        except Exception as exc:
            errors["OVATION"]=f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        try:
            v1=ctx["v1"];norm=ctx["norm"]
            mean=solar.mean(0).astype(np.float32)
            ns=v1.normalize_solar(mean,norm)
            rng=np.asarray(norm["omni"]["range"],dtype=np.float32)
            lower=np.asarray(norm["omni"]["min"],dtype=np.float32)
            rec["v1_solar_clipped_fields"]=int(((mean<lower)|(mean>lower+rng)).sum())
            rg=float(norm["aurora"]["range"]);mi=float(norm["aurora"]["min"])
            rec["v1_known_flux_clipped_for_conditioning"]=int(((np.log1p(f[s])<mi)|(np.log1p(f[s])>mi+rg)).sum())
            seed=ctx["d"].stable_seed("stage12_v1",case["case"])%(2**32-1)
            pred=v1.run_conditional(ctx["vm"],ctx["device"],f,s,ns,norm,seed)
            arrays["v1"]=overlay(pred,f,s);rec["v1_seed"]=seed
        except Exception as exc:
            errors["V1"]=f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
    else:
        errors.update(OVATION="No verified event solar vector",V1="No verified event solar vector")
    try:
        predict_v2(case,ctx,steps,draws,arrays)
    except Exception as exc:
        errors["C1/V2"]=f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    # Both comparison and raw OVATION recorded; a gap cannot have RMSE without reference.
    rec.update(diagnostics(arrays,f,s),method_errors=errors,seconds=time.perf_counter()-t0)
    folder=output/case["sensor"];folder.mkdir(exist_ok=True)
    npz=folder/(case["case"]+".npz")
    extra={"processed_polar_map":case["processed_image"]} if "processed_image" in case else {}
    np.savez_compressed(npz,observed_flux=f,known=s,gap=~s,mlat=LAT,mlt=MLT,
                        mode=np.array(case["mode"]),**extra,**arrays)
    rec["npz"]=str(npz.relative_to(output));rec["npz_sha256"]=sha(npz)
    fig=folder/(case["case"]+".png")
    plot_case(fig,case,arrays)
    rec["figure"]=str(fig.relative_to(output));rec["figure_sha256"]=sha(fig)
    return rec


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    modes=ap.add_mutually_exclusive_group(required=True)
    for name in ("self-test","preflight","smoke","run-test"):
        modes.add_argument("--"+name,action="store_true")
    ap.add_argument("--device",default="npu:0")
    ap.add_argument("--private-manifest",type=Path,default=os.environ.get("AURORA_STAGE12_MANIFEST"),
                    help="Separately delivered frozen case, source and checkpoint identities")
    ap.add_argument("--data-root",type=Path)
    ap.add_argument("--stage10-root",type=Path)
    ap.add_argument("--stage7-result",type=Path)
    ap.add_argument("--stage9-result",type=Path)
    ap.add_argument("--cal-result",type=Path)
    ap.add_argument("--v1-checkpoint",type=Path,default=ROOT/"ckpt/cond/aurora_diff_best.pth")
    ap.add_argument("--v1-norm",type=Path,default=ROOT/"ckpt/cond/norm_params.pkl")
    ap.add_argument("--omni-root",type=Path)
    ap.add_argument("--polar-archive",type=Path,
                    help="Trusted local historical processed NPY; legacy threshold proxy only")
    ap.add_argument("--polar-native-npz",type=Path,help="True coverage: utc, flux, observed, mlat, mlt; optional solar")
    ap.add_argument("--polar-native-provenance",help="Source and coverage/quality flag provenance, no flux threshold; required with native NPZ")
    ap.add_argument("--sensor",choices=("both","SSUSI","Polar"),default="both")
    ap.add_argument("--output-root",type=Path)
    args=ap.parse_args()
    if args.self_test:
        self_test();return
    manifest=load_private_manifest(args.private_manifest)
    data=args.data_root or Path(manifest["data_root"])
    out_base=data/"aurora_v2"
    args.stage10_root=args.stage10_root or out_base/"stage10_frozen_test_v3"
    args.stage7_result=args.stage7_result or out_base/"stage7_loss_train/stage7_loss_summary.json"
    args.stage9_result=args.stage9_result or out_base/"stage9_diffusion_train/stage9_diffusion_summary.json"
    args.cal_result=args.cal_result or out_base/"stage9_calibrate/stage9_calibrate_summary.json"
    args.omni_root=args.omni_root or Path(manifest["omni_root"])
    args.polar_archive=args.polar_archive or data/"real_aurora_data_polar/1996/resampled_5min_1996_0405.npy"
    mode="preflight" if args.preflight else "smoke" if args.smoke else "frozen"
    # Identical 300-step V1 in smoke, with a smaller V2 ensemble ONLY for execution check.
    steps,draws=(4,4) if args.smoke else (10,64)
    out=(args.output_root or out_base/("stage12_natural_gap_"+mode)).resolve()
    inputs=[ROOT,args.stage10_root,args.stage7_result.parent,args.stage9_result.parent,args.cal_result.parent,
            args.v1_checkpoint.parent,args.v1_norm.parent,args.omni_root,args.polar_archive.parent]
    if args.polar_native_npz:
        require(out not in args.polar_native_npz.resolve().parents,"Output contains native Polar input")
    for pth in inputs:
        r=pth.resolve()
        require(out!=r and r not in out.parents and out not in r.parents,f"Output must be independent of {r}")
    out.mkdir(parents=True,exist_ok=False)
    dest=out/"stage12_summary.json"
    report=dict(stage=12,status="running",run_mode=mode,requested_sensor=args.sensor,
                training_performed=False,calibration_refit=False,reserve_2009_opened=False,
                script_sha256=sha(Path(__file__)),private_manifest_sha256=sha(args.private_manifest),frozen=FROZEN,effective_v2_steps=steps,effective_v2_draws=draws,
                evaluation="Gap reconstruction of fixed observations; no artificial holdout in Stage 12",
                limitations=["SSUSI gaps include native no-coverage and QC-excluded cells.",
                             "Polar historical threshold proxy is NOT a native coverage mask.",
                             "No independent truth in gaps; no accuracy ranking, RMSE/CRPS/coverage in gap.",
                             "V2/C1 trained on SSUSI; application to Polar is cross-instrument and exploratory.",
                             "80% interval calibration from artificial holdouts does not establish native-gap coverage."],
                cases=[],errors=[])
    exit_code=0
    try:
        cases=[]
        if args.sensor in ("both","SSUSI"):
            cases.extend(load_ssusi(args.stage10_root,manifest))
        if args.sensor in ("both","Polar"):
            cases.extend(load_polar(args.polar_archive,args.polar_native_npz,args.polar_native_provenance,manifest))
        report["all_fixed_cases"]=[r["case"] for r in cases]
        if args.smoke:
            cases=[next(c for c in cases if c["sensor"]==sensor) for sensor in ("SSUSI","Polar")
                   if any(c["sensor"]==sensor for c in cases)]
        report["selected_cases"]=[r["case"] for r in cases]
        ctx=frozen_setup(args,report,not args.preflight,manifest)
        cache={}
        report["solar_manifest"]={}
        prepared=[]
        for case in cases:
            z,info=solar_for(case,ctx["p"],args.omni_root,cache)
            report["solar_manifest"][case["case"]]=info
            prepared.append((case,z))
            print(case["case"],"known",int(case["known"].sum()),"gap",int((~case["known"]).sum()),info["source"],flush=True)
        write_json(dest,report)
        if args.preflight:
            report["status"]="preflight_complete" if all(z is not None for _,z in prepared) else "preflight_partial_solar"
            report["mask_manifest"]=[{k:v for k,v in c.items() if k not in ("flux","known","processed_image","legacy_solar")}
                  | {"known_pixels":int(c["known"].sum()),"gap_pixels":int((~c["known"]).sum())} for c,_ in prepared]
        else:
            for i,(case,z) in enumerate(prepared,1):
                print(f"[{i}/{len(prepared)}] {case['case']} inference",flush=True)
                try:
                    rec=process_case(case,ctx,z,steps,draws,out)
                    report["cases"].append(rec)
                    print("  method_errors:",rec["method_errors"],"seconds:",round(rec["seconds"],1),flush=True)
                except Exception as exc:
                    report["errors"].append({"case":case["case"],"error":f"{type(exc).__name__}: {exc}"})
                    traceback.print_exc()
                write_json(dest,report)
            n_ok=sum(not c["method_errors"] for c in report["cases"])
            report["complete_case_count"]=n_ok
            report["status"]=mode+"_complete" if n_ok==len(prepared) and not report["errors"] else mode+"_partial"
            if n_ok<len(prepared) or report["errors"]:exit_code=2
    except Exception as exc:
        report["status"]="blocked"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["traceback"]=traceback.format_exc()
        traceback.print_exc()
        exit_code=1
    finally:
        write_json(dest,report)
        if not args.preflight:
            with zipfile.ZipFile(out/"Stage12_Evidence.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
                for path in sorted(out.rglob("*")):
                    if path.is_file() and path.suffix in (".json",".npz",".png"):
                        z.write(path,path.relative_to(out))
    print(dest,report["status"],flush=True)
    raise SystemExit(exit_code)


if __name__=="__main__":
    main()
