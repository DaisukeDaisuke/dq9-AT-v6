"""Compare entire model-fit joint tuple sets, not just survivor counts.

Ground truth is read only here, after both candidate searches. A graph budget
failure is not an empty candidate set and must not be reported as such.
"""
import argparse,csv,json,re
from pathlib import Path
from audit_oracle_tracks import distinct_matches,truth_rows

def read(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f,delimiter="\t"))

def key(r):
    z,y,a=map(int,(r["Z"],r["Y_model"],r["A_model"]))
    if z+y!=a: raise ValueError("bad joint tuple")
    return (r["path"],z,y,r["status"])

def compare(forward,reverse,log,truth,origin,end):
    m=re.search(r"completed=(\d+) limited=(\d+)",Path(log).read_text(encoding="utf-8"))
    if not m: raise ValueError("missing reverse completion report")
    f=read(forward); r=read(reverse)
    completed,limited=map(int,m.groups())
    if limited or completed!=len({x["path"] for x in f}):
        return {"comparison":"unresolved_limit","completed_paths":completed,"limited_paths":limited}
    a={key(x) for x in f if distinct_matches(x)}
    b={key(x) for x in r}
    t=truth_rows(truth);z=t[origin-1]["atDraws"];y=t[end-1]["atDraws"]-z
    def stats(s):
        return {"joint":len(s),"Z":len({x[1] for x in s}),
                "A":len({x[1]+x[2] for x in s}),"Y":sorted({x[2] for x in s}),
                "true_joint":sum(x[1]==z and x[2]==y for x in s),
                "unsupported":sum(x[3]=="unsupported" for x in s)}
    return {"comparison":"equal" if a==b else "different",
            "forward":stats(a),"micro_slide":stats(b),
            "forward_only":len(a-b),"reverse_only":len(b-a),
            "truth":{"Z":z,"Y":y,"A":z+y},"certified":False}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("forward","reverse","log","truth"):p.add_argument(n)
    p.add_argument("--origin",type=int,required=True);p.add_argument("--end",type=int,required=True)
    a=p.parse_args()
    result=compare(a.forward,a.reverse,a.log,a.truth,a.origin,a.end)
    print(json.dumps(result,indent=2));raise SystemExit(0 if result["comparison"]=="equal" else 3)