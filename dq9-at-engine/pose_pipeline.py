"""Production image/ROM build and independent observation/seed evaluation."""
import argparse
import json
import subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def detector_observations(data,end):
    out=[]
    for row in data:
        f=int(row["frame"])
        if not 1<=f<=end:continue
        for i,g in enumerate(row["groups"]):
            weights={}
            for alt in [g]+g.get("alternatives",[]):
                s=int(alt["species"])
                weights[s]=max(weights.get(s,0),float(alt["score"]),0)
            # Uncalibrated image boxes are metadata, not hard world guards.
            out.append(dict(frame=f,detector_group=f"G_{f}_{i}",optional=True,
                            alternatives=[dict(species=[s],weight=w) for s,w in sorted(weights.items())],
                            detector_evidence=g))
    return out

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    b=sub.add_parser("build-pose")
    for k in ("rom","frames","out"):b.add_argument(k,type=Path)
    for k in ("end","lag","active"):b.add_argument("--"+k,type=int,required=True)
    b.add_argument("--phase",type=int,choices=(0,1),required=True)
    b.add_argument("--tod",type=int,choices=(0,1),required=True)
    b.add_argument("--calibration",type=int,nargs="+",required=True)
    b.add_argument("--bias-radius",type=float,default=0.)
    b.add_argument("--budget",type=int,default=100000)
    b.add_argument("--detect",action="store_true")
    b.add_argument("--stride",type=int,default=30)
    b.add_argument("--proposals",type=int,default=4)
    o=sub.add_parser("observe-pose")
    o.add_argument("graph",type=Path);o.add_argument("observations",type=Path);o.add_argument("out",type=Path)
    o.add_argument("--seed",type=int);o.add_argument("--lo",type=int,default=0);o.add_argument("--hi",type=int,default=5000)
    o.add_argument("--budget",type=int,default=200000)
    a=p.parse_args(argv)
    if a.command=="build-pose":
        from run import resources,image_evidence
        from player.pose_paths import generate
        a.out=a.out.resolve();a.out.mkdir(exist_ok=False,parents=True)
        n=generate(a.rom,a.frames,a.out/"paths",a.end,a.lag,a.active,a.phase,a.tod,a.calibration,bias_radius=a.bias_radius)
        resources(a.rom,a.out/"rom")
        binary=a.out/"pose_region"
        subprocess.run(["g++","-std=c++20","-O2",str(ROOT/"src/pose_region.cpp"),"-o",str(binary)],check=True)
        result=subprocess.run([str(binary),str(a.out/"rom"),str(a.out/"paths/manifest.tsv"),str(a.out/"graph"),str(a.budget)])
        status=dict(certified=False,complete=result.returncode==0,paths=n,continuous_remainder="UNRESOLVED",
                    seed_input=False,image_end=a.end,lookahead=a.lag,reason="finite image pose hypotheses; not full region coverage")
        (a.out/"build.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
        if result.returncode:raise SystemExit(result.returncode)
        if a.detect:
            if a.stride<=0 or a.proposals<=0:raise ValueError("invalid detector stride/proposals")
            a.temporal=False
            image_evidence(a,{"F01":{"zone":20001}},a.out)
            data=json.loads((a.out/"observations.json").read_text(encoding="utf-8"))
            (a.out/"pose-observations.json").write_text(json.dumps(detector_observations(data,a.end),indent=2),encoding="utf-8")
        print(json.dumps(status))
    else:
        from pose_region_view import evaluate
        if Path(str(a.graph)+".diagnostic.txt").exists():raise ValueError("validation-only snapshot graph")
        result=evaluate(a.graph,json.loads(a.observations.read_text(encoding="utf-8")),a.seed,a.lo,a.hi,a.budget)
        with a.out.open("x",encoding="utf-8") as f:json.dump(result,f,separators=(",",":"))
        print(json.dumps({k:v for k,v in result.items() if k not in ("supported_edges","edge_matches","terminals","model_joint","rank")}))

if __name__=="__main__":main()