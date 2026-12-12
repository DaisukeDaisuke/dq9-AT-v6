"""Independent guest audit; no inference input."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from guest_identification import replay, signature, exogenous
from capture import check_checkpoint

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("exe","rom","movie","dst","out"):
        p.add_argument(k,type=lambda s:Path(s).resolve())
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--offset",type=int,default=312)
    p.add_argument("--frames",type=int,default=640)
    p.add_argument("--indices",type=int,nargs="+",required=True)
    p.add_argument("--allow-crc-mismatch",action="store_true")
    a=p.parse_args()
    a.out.mkdir()
    check_checkpoint(a.dst)
    origin=replay(a,a.dst)
    base=origin["atDraws"]
    if base not in a.indices:raise ValueError("include unchanged origin")
    def job(z):
        data=replay(a,a.out/"origin.dst",z)
        (a.out/f"{z}.json").write_text(json.dumps(data),encoding="utf-8")
        return z,data
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=dict(pool.map(job,a.indices))
    truth=results[base]
    assert all(t[0]["enemies"]==truth[0]["enemies"] and t[0]["timer"]==truth[0]["timer"] for t in results.values())
    summary=[];live=set(a.indices)
    for i,t in enumerate(truth):
        old=live.copy()
        live={z for z in live if signature(results[z][i],"species")==signature(t,"species") and exogenous(results[z][i])==exogenous(t)}
        if i==0 or old!=live or i==240 or i==a.frames:
            summary.append({"frame":t["frame"],"Z":sorted(live),"A":sorted({z+results[z][i]["Y"] for z in live})})
    report={"origin":origin["frame"],"base":base,"summary":summary,
            "first_difference":{z:{k:next((t["frame"] for x,t in zip(rs,truth) if signature(x,k)!=signature(t,k)),None) for k in ("species","coarse","exact")} for z,rs in results.items()}}
    (a.out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report))

if __name__=="__main__":main()