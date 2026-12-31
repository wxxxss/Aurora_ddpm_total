# 开发集身份校验
# 方法　对比冻结清单和输入标识，防止不同实验误用不同样本。
# 图件　本程序输出数值、清单或核查结果，不单独出图。
# 来源　aurora_v2/scripts/corpus_identity.py

"""Shared frozen-corpus identity guard for V2. No writes to source data."""

# 以原项目为基准解析导入和相对路径，保留已有的检查点及结果位置。
import sys as _eval_sys
from pathlib import Path as _EvalPath
_eval_root = _EvalPath(__file__).resolve().parents[3]
__file__ = str(_eval_root / 'aurora_v2/scripts/corpus_identity.py')
_eval_sys.path[:0] = [str(_EvalPath(__file__).parent), str(_eval_root)]

from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
import json
import stage5b_prepare as p

DATA_SHA="fd53b43fbbac46df0ac206d6eb04d1e63e9908f2c471a4faa1f52a3ae50133f0"
MANIFEST_SHA="46f290887f2af957c46a1755fe8e8c3b023e0a665686c1dc348202df5426278e"
CANDIDATES={"train":4497,"validation":5003}
PREPARED={"train":4465,"validation":4943}
PAIRED={"train":3140,"validation":3382}

def isolate(rows,audit):
    """Quarantine whole ambiguous identity groups, never choose overwritten data."""
    groups=defaultdict(list)
    for r in rows:groups[r["case"]].append(r)
    collisions={k:v for k,v in groups.items() if len(v)>1}
    audit["unique_case_ids"]=len(groups)
    audit["collision_groups"]=[{"case":k,"rows":[{x:r.get(x) for x in
        ("role","month","start","end","source","source_sha256","npz","npz_sha256","qc_status","solar_status")} for r in v]}
        for k,v in sorted(collisions.items())]
    dropped=[r for v in collisions.values() for r in v]
    audit["quarantined_rows"]=len(dropped)
    audit["quarantined_prepared"]=dict(Counter(r["role"] for r in dropped if r.get("npz")))
    audit["quarantined_paired"]=dict(Counter(r["role"] for r in dropped if r.get("npz") and r.get("solar_status")=="raw_complete"))
    p.require(all(len({(r["role"],r["month"]) for r in v})==1 for v in collisions.values()),
              "Case collision crosses data split/month")
    kept=[r for r in rows if r["case"] not in collisions]
    p.require(len({r["case"] for r in kept})==len(kept),"Unresolved case collision")
    return kept

def load_checked_rows(root,report):
    root=Path(root).resolve()
    audit=report["manifest_identity"]={}
    mf=root/"manifest.jsonl";sf=root/"stage5b_full_summary.json"
    p.require(p.sha(sf)==DATA_SHA and p.sha(mf)==MANIFEST_SHA,"Frozen corpus fingerprint differs")
    d=json.loads(sf.read_text())
    p.require(d["status"]=="full_complete" and not d["errors"] and d["reserved_years_opened"] is False,"Corpus gate")
    rows=[json.loads(s) for s in mf.read_text().splitlines() if s.strip()]
    audit["original_rows"]=len(rows)
    audit["original_candidates"]=dict(Counter(r["role"] for r in rows))
    audit["original_prepared"]=dict(Counter(r["role"] for r in rows if r.get("npz")))
    audit["original_paired"]=dict(Counter(r["role"] for r in rows if r.get("npz") and r.get("solar_status")=="raw_complete"))
    p.require(len(rows)==9500 and audit["original_candidates"]==CANDIDATES,"Candidate count differs")
    p.require(audit["original_prepared"]==PREPARED and audit["original_paired"]==PAIRED,"Prepared/paired counts differ")
    for r in rows:
        role=r["role"];month=r["month"];a=datetime.fromisoformat(r["start"]);b=datetime.fromisoformat(r["end"])
        p.require((role=="train" and "2006-02"<=month<="2006-12") or
                  (role=="validation" and "2007-01"<=month<="2007-12"),"Forbidden split")
        p.require(a.strftime("%Y-%m")==b.strftime("%Y-%m")==month and a<b,"Invalid acquisition interval")
        if r.get("npz"):
            rel=Path(r["npz"])
            p.require(not rel.is_absolute() and len(rel.parts)==3 and rel.parts[:2]==(role,month)
                      and rel.name==r["case"]+".npz" and (root/rel).resolve().is_relative_to(root),
                      "Unexpected NPZ path")
    kept=isolate(rows,audit)
    # A few conflicting filenames can be isolated without rebuilding 9408 arrays.
    # A systematic collision or count/schema mismatch is still a hard blocker.
    p.require(audit["quarantined_rows"]<=95,"More than 1% of candidates collide; inspect manifest")
    prepared=[r for r in kept if r.get("npz")]
    p.require(len({r["npz"] for r in prepared})==len(prepared),"Duplicate prepared paths")
    p.require(len({r["source"] for r in kept})==len(kept),"Duplicate source path")
    audit["retained_prepared"]=dict(Counter(r["role"] for r in prepared))
    audit["retained_paired"]=dict(Counter(r["role"] for r in prepared if r.get("solar_status")=="raw_complete"))
    p.require(all(audit["retained_prepared"].get(k,0)>0 and audit["retained_paired"].get(k,0)>0 for k in PREPARED),"Empty split")
    audit["policy"]="Quarantine every row sharing ambiguous case ID; original manifest untouched; retained NPZ individually SHA checked by consumers."
    return kept

def self_test():
    rows=[dict(case="A",role="train",month="2006-02",start="x",end="y",npz="a"),
          dict(case="A",role="train",month="2006-02",start="x",end="z",npz="a"),
          dict(case="B",role="validation",month="2007-01",npz="b")]
    audit={};kept=isolate(rows,audit)
    assert [r["case"] for r in kept]==["B"] and audit["quarantined_rows"]==2
    assert audit["quarantined_prepared"]=={"train":2}
    rows[1]["role"]="validation"
    try:isolate(rows,{})
    except ValueError:pass
    else:raise AssertionError("Cross-split collision accepted")
    print("Frozen manifest identity quarantine tests PASS")
