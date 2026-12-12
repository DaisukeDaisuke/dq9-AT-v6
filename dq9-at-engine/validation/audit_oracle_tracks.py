"""Oracle-observation validation; never import in the production solver.

Prepare paths from ROM/screenshots independently, then construct only selected
visible monster ID/coarse-XZ track observations. Instance IDs are fixture
selectors, not observations. Truth AT is used only after the candidate run.
"""
import argparse, csv, json
from pathlib import Path
from collections import Counter

def signed(v):
    return v if v < 2**31 else v-2**32

def truth_rows(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines()]

def write_tracks(truth, selections, output, end, step=2, radius=2):
    rows=truth_rows(truth)
    lines=[]
    # selection format: label, visual frame numbers, emulator instance selector.
    for label, frames, instance in selections:
        for f in frames:
            if f>end: continue
            if not 1<=f<=len(rows): raise ValueError("frame out of range")
            matches=[m for m in rows[f-1]["actors"]["monsters"] if m["instance"]==instance]
            if len(matches)!=1: raise ValueError(f"invalid fixture selection {label} {f}")
            m=matches[0]
            x,_,z=[signed(v)/4096 for v in m["xyzRaw"]]
            line=f"R_{label}\t{f}\t{m['species']}"
            if radius is not None:
                line+=f"\tworld_xz\t{round(x/step)*step}\t{round(z/step)*step}\t{radius}"
            lines.append(line)
    Path(output).write_text("\n".join(lines)+"\n",encoding="utf-8")

def distinct_matches(r):
    # Match each distinct observed track to a distinct model birth, with the
    # same birth explaining all samples of that track. This is only a model fit.
    groups=[]
    for g in r["track_history"].split(";"):
        if not g: continue
        _,_,births=g.split(":")
        groups.append(set(b for b in births.split(",") if b))
    groups.sort(key=len)
    def rec(i,used):
        if i==len(groups): return True
        return any(rec(i+1,used|{v}) for v in groups[i]-used)
    return bool(groups) and len(groups)==int(r["track_count"]) and rec(0,set())

def audit(candidates, truth, origin, end):
    actual=truth_rows(truth)
    z=actual[origin-1]["atDraws"]
    a=actual[end-1]["atDraws"]
    with Path(candidates).open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    def stats(rs):
        return dict(histories=len(rs),Z=len({r["Z"] for r in rs}),
                    A_model=len({r["A_model"] for r in rs}),
                    Y_values=sorted({int(r["Y_model"]) for r in rs}),
                    true_Z=sum(int(r["Z"])==z for r in rs),
                    true_A=sum(int(r["A_model"])==a for r in rs),
                    true_joint=sum(int(r["Z"])==z and int(r["A_model"])==a for r in rs))
    if any(int(r["frame"])!=end or int(r["entry_draws"])!=0 or
           int(r["Z"])+int(r["Y_model"])!=int(r["A_model"]) for r in rows):
        raise ValueError("bad candidate contract")
    return dict(origin=origin,end=end,truth=dict(Z=z,A=a,Y=a-z),
                all=stats(rows),model_distinct_fit=stats([r for r in rows if distinct_matches(r)]),
                not_model_mismatch=stats([r for r in rows if r["track_joint"]!="model_mismatch"]),
                joint_status=dict(Counter(r["track_joint"] for r in rows)),certified=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="mode",required=True)
    t=s.add_parser("tracks"); t.add_argument("truth");t.add_argument("selection_json")
    t.add_argument("output");t.add_argument("--end",type=int,required=True)
    t.add_argument("--step",type=float,default=2);t.add_argument("--radius",type=float,default=2)
    t.add_argument("--species-only",action="store_true")
    a=s.add_parser("audit");a.add_argument("candidates");a.add_argument("truth")
    a.add_argument("--origin",type=int,required=True);a.add_argument("--end",type=int,required=True)
    args=p.parse_args()
    if args.mode=="tracks":
        write_tracks(args.truth,json.loads(Path(args.selection_json).read_text(encoding="utf-8")),
                     args.output,args.end,args.step,None if args.species_only else args.radius)
    else:
        print(json.dumps(audit(args.candidates,args.truth,args.origin,args.end),indent=2))

if __name__=="__main__":
    main()