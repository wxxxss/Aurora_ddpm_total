#!/usr/bin/env python3
# 历史证据完整性
# 方法　在限定路径中核对训练曲线、权重、历史输入和标定记录的来源。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　paper_modif/Second_revision/Manuscript_Revision_V1/r02_history_audit.py

"""R02 bounded historical evidence recovery; no model execution or data modification.

Only output: results/r02_history_summary.json. Standard library + optional NumPy.
Pickle checkpoint metadata is inspected as opcodes, NEVER deserialized.
Candidate matches are leads, not certified provenance. No raw Polar threshold
test until the source and quality flags are independently confirmed.
"""
from __future__ import annotations

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'paper_modif/Second_revision/Manuscript_Revision_V1/r02_history_audit.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

import argparse
import csv
import hashlib
import io
import json
import math
import os
import pickletools
import re
import struct
import subprocess
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=Path("/home/docker/data/private/AuroraData")
MAX_TEXT=16*1024*1024
MAX_PICKLE=24*1024*1024
EXPECTED={"conditional":"875b88edf91ca2a56d7a3041d55f956ca1ff3243bd137a44ef3e534fbce7ed12",
          "unconditional":"8061c33f406e47ff2e793e96473c9d5eec1649bb70e02a1bc570bbcaace4bac3"}
HISTORICAL_RMSE={"conditional":.233,"unconditional":.641,"interpolation":.845}
FIG3_REPORTED={"train_first":.01221,"train_last":.000576,
               "validation_min":.001105,"validation_min_epoch":67}
IMAGE_EXT={".png",".webp",".jpg",".jpeg",".svg",".pdf"}
TEXT_EXT={".csv",".tsv",".json",".jsonl",".txt",".log",".out",".ipynb",".py",".m",".pro",".md",".yaml",".yml"}
ARRAY_EXT={".npy",".npz",".nc",".cdf",".sav",".fits",".fit",".h5",".hdf",".hdf5",".mat",".idl"}
SKIP={".git","__pycache__",".venv","venv","site-packages","node_modules","paper_modif","ckpt","data","datasets"}
KEYS={"epoch","train_loss","val_loss","best_val_loss","train_losses","val_losses","epoch_train_losses"}
NUM_OPS={"INT","BININT","BININT1","BININT2","LONG","LONG1","LONG4","FLOAT","BINFLOAT"}
MEMO_OPS={"PUT","BINPUT","LONG_BINPUT","MEMOIZE"}
STR_OPS={"UNICODE","BINUNICODE","SHORT_BINUNICODE","BINUNICODE8","STRING","BINSTRING","SHORT_BINSTRING"}

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def file_info(path,hash_file=False):
    s=path.stat()
    d={"path":str(path),"bytes":s.st_size,
       "mtime_utc":datetime.fromtimestamp(s.st_mtime,timezone.utc).isoformat()}
    if hash_file:d["sha256"]=sha(path)
    return d

def write_report(path,report):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def bounded_walk(root,depth=4,limit=12000,skip=SKIP):
    """No symlink traversal. Return deterministic candidate inventory and completeness."""
    root=Path(root)
    state={"root":str(root),"exists":root.is_dir(),"visited_files":0,
           "limit_hit":False,"depth_pruned_dirs":0,"errors":[]}
    files=[]
    if not state["exists"] or root.is_symlink():
        state["symlink_root_skipped"]=root.is_symlink()
        return files,state
    def onerror(e):
        state["errors"].append(type(e).__name__+": "+str(e))
    for current,dirs,names in os.walk(root,followlinks=False,onerror=onerror):
        cur=Path(current)
        level=len(cur.relative_to(root).parts)
        dirs[:]=sorted(d for d in dirs if d not in skip and not d.startswith(".")
                        and not (cur/d).is_symlink())
        if level>=depth:
            state["depth_pruned_dirs"]+=len(dirs)
            dirs[:]=[]
        for n in sorted(names):
            p=cur/n
            if p.is_symlink() or not p.is_file():continue
            if state["visited_files"]>=limit:
                state["limit_hit"]=True
                return files,state
            state["visited_files"]+=1
            files.append(p)
    return files,state

def float_value(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError,OverflowError):return None

def method_name(x):
    x=re.sub(r"[^a-z0-9]","",str(x).lower())
    if "residual" in x or "ovation" in x:return None
    if "uncond" in x or "nocond" in x:return "unconditional"
    if "interp" in x:return "interpolation"
    if "conditional" in x or "solarwind" in x or x in ("cond","ddpmcond"):return "conditional"
    return None

def row_scores(rows):
    """Accept explicit method/RMSE columns or explicit wide method RMSE columns."""
    by=defaultdict(list)
    times=defaultdict(list)
    rejected_dates=0
    unknown_dates=0
    for raw in rows:
        r={str(k).strip().lower():v for k,v in raw.items() if k is not None}
        date=next((str(r[k]) for k in ("utc","timestamp","datetime","date","time") if r.get(k)),None)
        if date and re.match(r"\d{4}[-/]\d{2}",date):
            if not re.match(r"2005[-/]01(?:[-/T ]|$)",date):
                rejected_dates+=1;continue
        else:
            # No time field is NOT evidence of January 2005.
            unknown_dates+=1;date=None
        if r.get("year") not in (None,"","2005",2005):
            rejected_dates+=1;continue
        entries=[]
        if "method" in r and "rmse" in r:
            entries.append((method_name(r["method"]),r["rmse"]))
        else:
            for k,v in r.items():
                if "rmse" in k:entries.append((method_name(k.replace("rmse","")),v))
        for m,v in entries:
            f=float_value(v)
            if m and f is not None and f>=0:
                by[m].append(f)
                if date:times[m].append(date)
    out={}
    for m,vs in by.items():
        avg=math.fsum(vs)/len(vs)
        out[m]={"n":len(vs),"mean_rmse":avg,"min_rmse":min(vs),"max_rmse":max(vs),
                "matches_table2_rounded":abs(avg-HISTORICAL_RMSE[m])<=.0005000001,
                "first_dated_utc":min(times[m]) if times[m] else None,
                "last_dated_utc":max(times[m]) if times[m] else None,
                "n_dated":len(times[m]),"n_unique_dated":len(set(times[m]))}
    return {"methods":out,"rows_other_dates_skipped":rejected_dates,
            "rows_undated":unknown_dates,
            "all_three_rounded_match":len(out)==3 and all(v["matches_table2_rounded"] for v in out.values()),
            "warning":"Rounded agreement is not run provenance. Mixed/duplicate rows, selection and units must be reviewed."}

def read_text(path):
    if path.stat().st_size>MAX_TEXT:raise ValueError("text exceeds size cap")
    return path.read_text(encoding="utf-8",errors="replace")

def inspect_text(path):
    raw=read_text(path)
    ext=path.suffix.lower()
    if ext in (".csv",".tsv"):
        rows=list(csv.DictReader(io.StringIO(raw),delimiter="\t" if ext==".tsv" else ","))
        result={"csv":row_scores(rows)}
        if rows:
            curves={}
            for key in rows[0]:
                if key is None:continue
                norm=re.sub(r"[^a-z]","",key.lower())
                if norm in ("trainloss","trainingloss","valLoss".lower(),"validationloss","epochtrainloss","epochtrainlosses","vallosses"):
                    vals=[float_value(r.get(key)) for r in rows]
                    if vals and all(v is not None for v in vals):
                        curves[key]=summarize_numeric(vals,keep=True)
            if curves:result["loss_curves"]=curves
        return result
    if ext==".ipynb":
        nb=json.loads(raw)
        src=[];outs=[]
        for cell in nb.get("cells",[]):
            v=cell.get("source","")
            src.append("".join(v) if isinstance(v,list) else str(v))
            for o in cell.get("outputs",[]):
                t=o.get("text",o.get("data",{}).get("text/plain",""))
                outs.append("".join(t) if isinstance(t,list) else str(t))
        raw="\n".join(src+outs)
        detail={"notebook_cells":len(nb.get("cells",[])),"saved_text_outputs":len(outs)}
    else:detail={}
    # Save compact targeted source lines, not whole logs/notebooks. Avoid
    # credential-bearing lines. Text hits are leads, not authenticated output.
    pattern=re.compile(r"0\.233\b|0\.641\b|0\.845\b|0\.01221\b|0\.000576\b|0\.001105\b|rmse_comparison_curve|metrics_visualization|epoch_train_losses|val_losses|loss_curves|LBHL|4400|40\s*erg|threshold|cutoff|quality.flag|aurora_img_20050101|omni_20050101_1min|ckptv2_unetv3|ckpt_v8",re.I)
    sensitive=re.compile(r"password|passwd|secret|api.?key|access.?token|authorization|private.?key|credential|https?://[^/\s]+@",re.I)
    hits=[]
    for i,line in enumerate(raw.splitlines(),1):
        if pattern.search(line) and not sensitive.search(line):
            # do not return broad full lines or base64/image outputs
            if len(line)>600:continue
            hits.append({"line":i,"text":line.strip()[:220]})
        if len(hits)>=10:break
    detail["targeted_text_hits"]=hits
    if ext==".json":
        try:
            q=json.loads(raw)
            if isinstance(q,dict):
                detail["top_keys"]=list(q)[:60]
                curves={}
                scores={}
                for key,value in q.items():
                    if isinstance(value,list) and 0<len(value)<=2000000:
                        k=key.lower()
                        if k in ("epoch_train_losses","val_losses","train_loss","val_loss","train_losses","validation_losses"):
                            vs=[float_value(v) for v in value]
                            if all(v is not None for v in vs):
                                curves[key]=summarize_numeric(vs,keep=k!="train_losses")
                        elif "rmse" in k and method_name(k.replace("rmse","").replace("scores","")):
                            vs=[float_value(v) for v in value]
                            if all(v is not None and v>=0 for v in vs):
                                m=method_name(k.replace("rmse","").replace("scores",""))
                                avg=math.fsum(vs)/len(vs)
                                scores[key]={"method":m,"n":len(vs),"mean_rmse":avg,
                                             "matches_table2_rounded":abs(avg-HISTORICAL_RMSE[m])<=.0005000001}
                if curves:detail["loss_curves"]=curves
                if scores:detail["undated_json_rmse_arrays"]=scores
            elif isinstance(q,list) and q and isinstance(q[0],dict):
                detail["json_rows"]=row_scores(q)
        except (ValueError,TypeError):pass
    return detail

def npy_header(path):
    """Read only the bounded NPY header as text; do not load object arrays."""
    with path.open("rb") as f:
        if f.read(6)!=b"\x93NUMPY":raise ValueError("not NPY")
        version=tuple(f.read(2))
        if version==(1,0):n=struct.unpack("<H",f.read(2))[0]
        elif version in ((2,0),(3,0)):n=struct.unpack("<I",f.read(4))[0]
        else:raise ValueError("unsupported NPY version")
        if n>65536:raise ValueError("header too large")
        return {"version":list(version),"header":f.read(n).decode("utf-8" if version==(3,0) else "latin1").strip()[:3000],
                "data_loaded":False}

def small_named_arrays(path):
    """Optional safe numeric metrics/loss arrays only, never raw data cubes.
    Limit decompressed size and never allow pickle. No writes.
    """
    try:
        import numpy as np
    except ImportError:
        return {"status":"numpy_unavailable"}
    def classify(name):
        k=Path(name).stem.lower()
        if "rmse" in k:
            m=method_name(k.replace("rmse","").replace("scores","").replace("score",""))
            if m:return "rmse",m
        if k in ("epoch_train_losses","val_losses","train_losses","train_loss","val_loss","validation_losses","training_losses"):
            return "loss",k
        return None
    def describe_array(a,kind):
        if a.ndim!=1 or a.dtype.kind not in "fiu" or not 0<a.size<=2000000:return {"status":"unsupported_numeric_shape_or_type"}
        vs=a.astype(float)
        if not np.isfinite(vs).all():return {"status":"nonfinite"}
        typ,name=kind
        if typ=="rmse":
            if np.any(vs<0):return {"status":"negative_rmse"}
            avg=float(vs.mean())
            return {"method":name,"n":int(vs.size),"mean_rmse":avg,
                    "matches_table2_rounded":abs(avg-HISTORICAL_RMSE[name])<=.0005000001,
                    "warning":"Undated array; historical run association unverified."}
        return summarize_numeric(vs.tolist(),keep=name!="train_losses")
    if path.suffix.lower()==".npy":
        kind=classify(path.name)
        if not kind or path.stat().st_size>MAX_TEXT:return {}
        return {path.name:describe_array(np.load(path,allow_pickle=False,mmap_mode="r"),kind)}
    out={}
    with zipfile.ZipFile(path) as z:
        selected=[i for i in z.infolist() if i.filename.endswith(".npy") and classify(i.filename)]
        if sum(i.file_size for i in selected)>MAX_TEXT:return {"status":"array_size_cap"}
        for i in selected[:20]:
            out[i.filename]=describe_array(np.load(io.BytesIO(z.read(i)),allow_pickle=False),classify(i.filename))
    return out

def inspect_candidate(path,hash_file=False):
    result=file_info(path,hash_file)
    try:
        ext=path.suffix.lower()
        if ext in TEXT_EXT:result.update(inspect_text(path))
        elif ext==".npy":
            result["npy"]=npy_header(path)
            if re.search(r"rmse|loss",path.name,re.I):result["named_numeric_arrays"]=small_named_arrays(path)
        elif ext==".npz":
            with zipfile.ZipFile(path) as z:
                result["npz_members"]=z.namelist()[:50]
            if re.search(r"rmse|loss|metric|score|history",path.name,re.I):result["named_numeric_arrays"]=small_named_arrays(path)
        # Optional native CDF/FITS/IDL data are inventory leads only.
    except Exception as e:result["inspection_error"]=type(e).__name__+": "+str(e)
    return result

def summarize_numeric(vs,keep=False):
    if not vs:return {"n":0}
    d={"n":len(vs),"first":vs[0],"last":vs[-1],"min":min(vs),
       "max":max(vs),"min_index_1based":vs.index(min(vs))+1}
    if keep and len(vs)<=300:d["values"]=vs
    return d

def metadata_literals(raw):
    """Recognize literal scalar/list values after named keys in pickle opcode
    stream. No execution, no tensor storage reads, no memo reference resolving.
    Not a complete pickle interpreter or a proof of top-level key provenance.
    """
    result=defaultdict(list)
    key=None;mode=None;vs=[];pending=0
    def finish(complete):
        if key is not None and mode=="list":
            result[key].append({"kind":"literal_list","complete":bool(complete and pending==0),
                                **summarize_numeric(vs,keep=key in ("val_losses","epoch_train_losses"))})
    for op,arg,pos in pickletools.genops(raw):
        name=op.name
        if key is not None:
            if name in MEMO_OPS or name=="FRAME":continue
            if mode=="expect":
                if name in NUM_OPS and type(arg) in (float,int) and math.isfinite(arg):
                    result[key].append({"kind":"literal_scalar","value":arg})
                    key=None;mode=None;continue
                if name=="EMPTY_LIST":
                    mode="list";vs=[];pending=0;continue
                key=None;mode=None
            elif mode=="list":
                if name in NUM_OPS and type(arg) in (float,int) and math.isfinite(arg):
                    if len(vs)>=2000000:
                        finish(False);key=None;mode=None
                    else:
                        vs.append(float(arg));pending+=1
                    continue
                if name=="MARK":continue
                if name in ("APPEND","APPENDS"):
                    pending=0;continue
                finish(name in STR_OPS or name in ("SETITEM","SETITEMS","STOP"))
                key=None;mode=None
        if name in STR_OPS and isinstance(arg,str) and arg in KEYS:
            key=arg;mode="expect"
    if key is not None:finish(False)
    return dict(result)

def inspect_checkpoint(path,expected=None):
    if not path.is_file() or path.is_symlink():return {"path":str(path),"exists":False,"symlink_skipped":path.is_symlink()}
    d=file_info(path,hash_file=expected is not None)
    d["exists"]=True
    if expected is not None:d["expected_sha_match"]=d["sha256"]==expected
    try:
        if not zipfile.is_zipfile(path):
            d["status"]="legacy_nonzip_not_deserialized";return d
        with zipfile.ZipFile(path) as z:
            infos=[i for i in z.infolist() if i.filename.rsplit("/",1)[-1]=="data.pkl"]
            if len(infos)!=1:raise ValueError("Expected one data.pkl")
            if infos[0].file_size>MAX_PICKLE:raise ValueError("metadata exceeds cap")
            raw=z.read(infos[0])
        d["metadata_sha256"]=hashlib.sha256(raw).hexdigest()
        d["metadata_bytes"]=len(raw)
        d["literal_metadata"]=metadata_literals(raw)
        d["status"]="opcode_scan_complete"
        curves={}
        for field in ("epoch_train_losses","val_losses"):
            values=d["literal_metadata"].get(field,[])
            if len(values)==1 and values[0].get("complete"):curves[field]=values[0]
        if len(curves)==2:
            a,b=curves["epoch_train_losses"],curves["val_losses"]
            if a.get("n")==b.get("n") and a.get("n",0)>0:
                d["figure3_comparison"]={"epochs_in_metadata":a["n"],
                    "train_first_abs_delta":abs(a["first"]-FIG3_REPORTED["train_first"]),
                    "train_last_abs_delta":abs(a["last"]-FIG3_REPORTED["train_last"]),
                    "validation_min_abs_delta":abs(b["min"]-FIG3_REPORTED["validation_min"]),
                    "validation_min_epoch_1based":b["min_index_1based"],
                    "warning":"Numerical proximity is not proof of the original figure, epoch offset, run source or training inputs."}
    except Exception as e:
        d["status"]="metadata_unresolved";d["error"]=type(e).__name__+": "+str(e)
    return d

def gather_h1(projects,data_root):
    report={"walks":[],"candidates":[],"known_inputs":[]}
    candidates=set()
    for project in projects:
        for name in ("res","reasult","result","results","logs","outputs","notebooks","evaluation"):
            fs,state=bounded_walk(project/name,depth=4,limit=10000)
            report["walks"].append(state)
            for p in fs:
                n=p.name.lower()
                if p.suffix.lower() in TEXT_EXT|IMAGE_EXT|{".npy",".npz"} and (
                    re.search(r"rmse|metric|compar|indice|200501|january|merge|score|eval|test_ddpm",str(p.relative_to(project)).lower())
                    or p.suffix.lower() in (".log",".out",".ipynb")):
                    candidates.add(p)
        fs,state=bounded_walk(project,depth=0,limit=2000)
        report["walks"].append(state)
        for p in fs:
            if p.suffix.lower() in (".ipynb",".log",".out") or re.search(r"test_ddpm_indice|merge|metric|rmse",p.name.lower()):
                candidates.add(p)
    for rel in ("generated_aurora_data/2005_omni_aurora/aurora_img_20050101.npy",
                "omni_real_data/omni_1min_pro/2005/omni_20050101_1min.npy"):
        p=data_root/rel
        report["known_inputs"].append(inspect_candidate(p) if p.is_file() else {"path":str(p),"exists":False})
    def rank(p):
        n=p.name.lower();ext=p.suffix.lower()
        return (0 if ext in (".csv",".json",".npy",".npz") and re.search(r"rmse|metric|score",n) else
                1 if ext in (".ipynb",".log",".out",".txt",".py") else 2,str(p))
    ordered=sorted(candidates,key=rank)
    report["candidate_total"]=len(ordered)
    report["inspection_cap"]=100
    for p in ordered[:100]:
        try:report["candidates"].append(inspect_candidate(p,p.suffix.lower() in IMAGE_EXT and p.stat().st_size<=MAX_TEXT))
        except Exception as e:report["candidates"].append({"path":str(p),"error":str(e)})
    report["candidate_list_truncated"]=len(ordered)>100
    report["figure11_reference_sha256"]="a202f7edd4e90068cd34de13bf05de6b9370a068ee19892c31a30020377b62aa"
    report["rounded_match_candidates"]=[x["path"] for x in report["candidates"] if x.get("csv",x.get("json_rows",{})).get("all_three_rounded_match")]
    return report

def gather_h2(projects,data_root):
    report={"walks":[],"candidates":[],"raw_data_inventory":{}}
    root=data_root/"real_aurora_data_polar"
    files,state=bounded_walk(root,depth=5,limit=25000,skip={".git","__pycache__"})
    report["walks"].append(state)
    report["raw_data_inventory"]={"extension_counts":dict(Counter(p.suffix.lower() for p in files)),
        "top_directory_counts":dict(Counter(p.relative_to(root).parts[0] for p in files)),
        "note":"File names and headers do not authenticate pre-QC calibration or native validity flags."}
    candidates=[]
    for p in files:
        if p.suffix.lower() not in ARRAY_EXT|TEXT_EXT:continue
        name=str(p.relative_to(root)).lower()
        if re.search(r"1996|96040[13]|9604|9605|lbhl|uncensor|pre.?qc|calibr|quality|threshold|raw",name):
            candidates.append(p)
    for project in projects:
        fs,state=bounded_walk(project,depth=0,limit=2000)
        report["walks"].append(state)
        candidates.extend(p for p in fs if p.suffix.lower() in TEXT_EXT and re.search(r"polar|uvi|lbhl|calibr|preprocess",p.name,re.I))
        for folder in ("polar","uvi","preprocess","preprocessing","data_processing","scripts"):
            fs,state=bounded_walk(project/folder,depth=3,limit=4000)
            report["walks"].append(state)
            candidates.extend(p for p in fs if p.suffix.lower() in TEXT_EXT and re.search(r"polar|uvi|lbhl|calibr|threshold",str(p),re.I))
    def rank(p):
        n=p.name.lower()
        return (0 if re.search(r"uncensor|pre.?qc|calibr|quality|threshold|lbhl",n) else
                1 if re.search(r"1996040[13]|96040[13]|resampled_5min_1996_0405",n) else
                2 if p.suffix.lower() in TEXT_EXT else 3,str(p))
    ordered=sorted(set(candidates),key=rank)
    report["candidate_total"]=len(ordered);report["inspection_cap"]=60
    for p in ordered[:60]:
        try:report["candidates"].append(inspect_candidate(p))
        except Exception as e:report["candidates"].append({"path":str(p),"error":str(e)})
    report["candidate_list_truncated"]=len(ordered)>60
    report["postprocessed_reference"]={"path":str(root/"1996/resampled_5min_1996_0405.npy"),
        "previously_audited_case_maxima":[4.043886297529739,32.332662872235524],
        "status":"already_processed_not_pre40_evidence"}
    report["threshold_sensitivity_performed"]=False
    return report

def gather_h3(root,projects):
    # Match known archive folders only; no re-inventory of all 1054 weights.
    archive_final,archive_old=projects[1:3]
    groups=[("current_conditional",root/"ckpt/cond",EXPECTED["conditional"]),
            ("archive_conditional",archive_final/"ckpt/cond/ckptv2_unetv3",EXPECTED["conditional"]),
            ("current_unconditional",root/"ckpt/uncond",EXPECTED["unconditional"]),
            ("archive_unconditional",archive_old/"ckpt/diffusion_ckpt_simplenet/ckpt_v8",EXPECTED["unconditional"])]
    out={"groups":[],"figure3_reference_sha256":"7972230dc31655476a5c27b9989fd282bb444bfaff72fb9b4b34cc5d75845b3f",
         "figure3_reported_values":FIG3_REPORTED}
    for name,folder,expected in groups:
        item={"group":name,"folder":str(folder),"exists":folder.is_dir(),"checkpoints":[],"sidecars":[]}
        out["groups"].append(item)
        item["checkpoints"].append(inspect_checkpoint(folder/"aurora_diff_best.pth",expected))
        if not folder.is_dir():continue
        # Final checkpoint and latest numbered epoch can hold full history even
        # when best checkpoint was saved before epoch 100.
        other=[]
        final=folder/"aurora_diff_final.pth"
        if final.is_file():other.append(final)
        epoch_files=[]
        for p in folder.glob("checkpoint_epoch_*.pth"):
            m=re.fullmatch(r"checkpoint_epoch_(\d+)\.pth",p.name)
            if m and p.is_file() and not p.is_symlink():epoch_files.append((int(m[1]),p))
        if epoch_files:other.append(max(epoch_files,key=lambda x:x[0])[1])
        for p in other:
            item["checkpoints"].append(inspect_checkpoint(p))
        for p in sorted(folder.iterdir()):
            if not p.is_file() or p.is_symlink():continue
            if p.suffix.lower() in TEXT_EXT|IMAGE_EXT|{".pkl",".npy",".npz"} and re.search(r"loss|train|log|config|manifest|norm|history|args|epoch|curve",p.name,re.I):
                if len(item["sidecars"])>=30:break
                item["sidecars"].append(inspect_candidate(p,p.stat().st_size<=MAX_TEXT))
        item["figure3_exact_image_matches"]=[r["path"] for r in item["sidecars"] if r.get("sha256")==out["figure3_reference_sha256"]]
    # Current and historical source copies are not assumed to have produced weights.
    out["source_candidates"]=[]
    for project in projects:
        for rel in ("train.py","data/dataset_diff2.py","models/unet.py","models/unet_v3.py","models/simplenet.py"):
            p=project/rel
            if p.is_file() and not p.is_symlink():
                out["source_candidates"].append(file_info(p,True))
    return out

def table3(root):
    p=root/"paper_modif/First_revision/R1-2/r1_2_results/metrics_per_sample.csv"
    if not p.is_file():return {"status":"missing","path":str(p)}
    with p.open(newline="",encoding="utf-8-sig") as f:
        rows=[r for r in csv.DictReader(f) if r["year"]=="2005" and r["phase_sample"].lower()=="true" and r["method"]=="conditional"]
    vals=[float(r["rmse"]) for r in rows]
    return {"status":"checked","n":len(vals),"sha256":sha(p),
            "mean_rmse":math.fsum(vals)/len(vals) if vals else None,
            "first_utc":min(r["utc"] for r in rows) if rows else None,
            "last_utc":max(r["utc"] for r in rows) if rows else None,
            "mask_pixel_counts":sorted(set(int(r["n_pixels"]) for r in rows))}

def self_test():
    import pickle  # only serialize synthetic literals for this test; never load
    import tempfile
    q={"epoch":100,"epoch_train_losses":[.01221,.001,.000576],
       "val_losses":[.007,.001105,.002],"model_state_dict":{}}
    for proto in (2,4,5):
        v=metadata_literals(pickle.dumps(q,protocol=proto))
        assert v["epoch"][0]["value"]==100
        assert v["epoch_train_losses"][0]["complete"]
        assert v["epoch_train_losses"][0]["n"]==3
        assert v["val_losses"][0]["min_index_1based"]==2
    a=row_scores([{"utc":"2005-01-01","method":m,"rmse":str(v)}
                  for m,v in HISTORICAL_RMSE.items()])
    assert a["all_three_rounded_match"] and a["rows_undated"]==0
    assert not row_scores([{"utc":"2006-01-01","method":"conditional","rmse":".233"}])["methods"]
    assert method_name("unconditional_rmse")=="unconditional"
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"sample.pth"
        with zipfile.ZipFile(p,"w") as z:z.writestr("sample/data.pkl",pickle.dumps(q,protocol=2))
        v=inspect_checkpoint(p)
        assert v["figure3_comparison"]["epochs_in_metadata"]==3
        fs,state=bounded_walk(Path(d),depth=0,limit=1)
        assert len(fs)==1 and state["visited_files"]==1
    print("R02 synthetic opcode, CSV and bounded-inventory checks passed.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--project-root",type=Path,default=ROOT)
    p.add_argument("--archive-final",type=Path,default=Path("/home/docker/code/Aurora_DDPM_final"))
    p.add_argument("--archive-old",type=Path,default=Path("/home/docker/code/Aurora_DDPM"))
    p.add_argument("--data-root",type=Path,default=DATA)
    p.add_argument("--output",type=Path,default=HERE/"results/r02_history_summary.json")
    args=p.parse_args()
    if args.self_test:self_test();return
    r={"stage":"R02 bounded historical evidence audit","status":"running","utc":datetime.now(timezone.utc).isoformat(),
       "errors":[],"limitations":["This is an evidence inventory, not authentication of historical runs.",
        "Search is limited to named project result/log folders and Polar data root; depth and count caps are reported.",
        "No symlink traversal inside inventory, no full-server search, no GPU/NPU, no inference, no training.",
        "Checkpoint ZIP data.pkl opcodes are inspected without deserialization; legacy/unsupported metadata may remain unresolved.",
        "Checkpoint literal key hits may occur inside nested structures; no source/data lineage proven by key names.",
        "No numerical Polar threshold test until genuinely pre-QC calibrated source and flags are confirmed.",
        "No candidate is automatically accepted based on matching rounded averages, filename, timestamp or metadata." ]}
    try:
        r["git_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=args.project_root,text=True).strip()
        r["script_sha256"]=sha(Path(__file__))
        projects=[args.project_root,args.archive_final,args.archive_old]
        for label,fn in (("H1_table2",lambda:gather_h1(projects,args.data_root)),
                         ("H2_polar",lambda:gather_h2(projects,args.data_root)),
                         ("H3_training",lambda:gather_h3(args.project_root,projects)),
                         ("table3_reference",lambda:table3(args.project_root))):
            print("Auditing "+label,flush=True)
            try:r[label]=fn()
            except Exception as e:r["errors"].append({"task":label,"error":type(e).__name__+": "+str(e)})
            write_report(args.output,r)
        r["status"]="complete" if not r["errors"] else "partial"
    except Exception as e:
        r["status"]="blocked";r["errors"].append({"task":"setup","error":type(e).__name__+": "+str(e)})
    finally:write_report(args.output,r)
    print(json.dumps({"status":r["status"],"errors":r["errors"],"output":str(args.output)},ensure_ascii=False,indent=2))
    if r["status"]!="complete":raise SystemExit(2)

if __name__=="__main__":main()
