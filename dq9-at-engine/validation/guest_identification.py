"""Independent, validation-only exact guest counterfactual experiment.

The same DST is restored for every Z. Only AT is changed by v9 at-shift.
The search uses enemy observations, not the reference future AT/Y. Movie
inputs are held fixed; measured exogenous paths are compared afterwards.
No claim of fixed-path identification for variants whose paths differ.
"""
import argparse
import concurrent.futures
import json
from pathlib import Path
import struct
import subprocess
from collections import Counter

from capture import check_checkpoint


def jump(seed, count):
    a, b = 0x41c64e6d, 0x3039
    mask = 0xffffffff
    while count:
        if count & 1:
            seed = (seed*a+b)&mask
        b = (a*b+b)&mask
        a = a*a&mask
        count >>= 1
    return seed


def replay(args, dst, z=None):
    meta = Path(str(dst)+".meta").read_text(encoding="utf-8").split()
    cmd = [args.exe, args.rom, args.movie, "--restore", str(dst)]
    if meta[4] == "1":
        cmd += ["--seed", meta[5]]
    if args.allow_crc_mismatch:
        cmd += ["--allow-crc-mismatch"]
    def unpack(b, fmt, off=0):
        return struct.unpack_from("<"+fmt, b, off)[0]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True, encoding="utf-8") as p:
        def recv():
            while True:
                line = p.stdout.readline()
                if not line:
                    raise RuntimeError("guest exited")
                if line.startswith("{"):
                    value = json.loads(line)
                    if value.get("ok") is False:
                        raise RuntimeError(value)
                    return value
        def send(c):
            p.stdin.write(c+"\n")
            p.stdin.flush()
            return recv()
        def mem(addr,n):
            return bytes.fromhex(send(f"memory {addr} {n}")["hex"])
        try:
            start = recv()
            assert start["at"] == jump(args.seed, start["atDraws"])
            if z is None:
                status = send(f"step {args.offset}")
                send("save "+json.dumps(str(args.out/"origin.dst")))
                return status
            shifted = send(f"at-shift {(z-start['atDraws'])&0xffffffff}")
            assert shifted["written"] == jump(args.seed,z)
            rows = []
            for i in range(args.frames+1):
                s = send("step 1") if i else send("status")
                assert s["frame"] == start["frame"]+i
                y = s["atDraws"]-start["atDraws"]
                assert s["atResets"] == start["atResets"]
                assert s["at"] == jump(args.seed,z+y)
                a = send("actors")
                party = []
                ptrs = struct.unpack("<4I",mem(0x020f33e0,16))
                for ptr in ptrs:
                    if 0x02000000 <= ptr <= 0x023ffe00:
                        b = mem(ptr,0x60)
                        party.append([unpack(b,"H"),unpack(b,"H",6),
                                      *struct.unpack_from("<4i",b,0x44),unpack(b,"i",0x54)])
                    else:
                        party.append(None)
                leader = mem(a["leaderPtr"],0x15c)
                times = list(struct.unpack("<6I",mem(0x020f378c,24)))
                loop = unpack(mem(0x02114af0,4),"I")
                enemies = []
                for m in a["monsters"]:
                    b = mem(m["ptr"],0x180)
                    enemies.append(dict(wall=(b[0xe0]>>6)&1,goal=unpack(b,"h",0xae),
                        turn=unpack(b,"h",0xb0),speed=unpack(b,"h",0xb2),
                        slot=m["slot"],instance=m["instance"],
                        species=m["species"],group=m["spawnTable"],
                        zone=unpack(b,"H",6),node=unpack(b,"H",0xb8),
                        target=unpack(b,"H",0x164),xyz=list(struct.unpack_from("<3i",b,0x44)),
                        yaw=unpack(b,"i",0x54),state=unpack(b,"i",0x130),
                        previous=unpack(b,"i",0x134),mode=b[0x138],
                        clock=unpack(b,"I",0x14c),detect=unpack(b,"I",0x154),
                        flags=unpack(b,"H"),flag17b=b[0x17b],flag17c=b[0x17c],flag17d=b[0x17d]))
                zones=mem(0x020fdaac,0x314*4)
                zone=unpack(leader,"H",6)
                active=[zones[j:j+0x314] for j in range(0,len(zones),0x314)
                        if unpack(zones,"H",j)==zone]
                timer=unpack(active[0],"i",8) if len(active)==1 else None
                rows.append(dict(frame=s["frame"],Y=y,party=party,loop=loop,times=times,
                    player=dict(zone=zone,xyz=list(struct.unpack_from("<3i",leader,0x44)),
                                yaw=unpack(leader,"i",0x54),node=unpack(leader,"H",0xb8)),
                    timer=timer,enemies=enemies))
            return rows
        finally:
            if p.poll() is None:
                try:
                    send("quit")
                except Exception:
                    p.kill()


def signature(row, kind):
    # Full-slot positive/negative observations; do not use instance or slot
    # as the key for species/position. Coarse positions are 2-unit bins.
    def item(m):
        if kind=="species":
            return (m["species"],)
        if kind=="coarse":
            return (m["species"],round(m["xyz"][0]/8192),round(m["xyz"][2]/8192))
        return (m["species"],*m["xyz"])
    return Counter(item(m) for m in row["enemies"])


def exogenous(row):
    # Deliberately omit generated enemy state and generation timer.
    return row["player"],row["party"],row["loop"],row["times"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("exe","rom","movie","dst","out"):
        p.add_argument(k,type=lambda x:str(Path(x).resolve()))
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--offset",type=int,default=312)
    p.add_argument("--frames",type=int,default=348)
    p.add_argument("--lo",type=int,required=True)
    p.add_argument("--hi",type=int,required=True)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--allow-crc-mismatch",action="store_true")
    a=p.parse_args()
    a.out=Path(a.out);a.out.mkdir(parents=True,exist_ok=True)
    check_checkpoint(a.dst)
    assert 0<=a.lo<=a.hi and a.offset>0 and a.frames>0
    origin=replay(a,a.dst);base=origin["atDraws"]
    assert a.lo<=base<=a.hi
    dst=a.out/"origin.dst"
    truth=replay(a,dst,base)
    (a.out/"truth.json").write_text(json.dumps(truth),encoding="utf-8")
    def job(z):
        rows=truth if z==base else replay(a,dst,z)
        if rows[0]["enemies"]!=truth[0]["enemies"] or rows[0]["timer"]!=truth[0]["timer"]:
            raise RuntimeError("initial state changed")
        exo=next((r["frame"] for r,t in zip(rows,truth) if exogenous(r)!=exogenous(t)),None)
        mismatch={k:next((r["frame"] for r,t in zip(rows,truth) if signature(r,k)!=signature(t,k)),None)
                  for k in ("species","coarse","exact")}
        return dict(Z=z,Y=rows[-1]["Y"],A=z+rows[-1]["Y"],exo=exo,mismatch=mismatch,
                    at_by_frame=[z+r["Y"] for r in rows])
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for result in pool.map(job,range(a.lo,a.hi+1)):
            results.append(result)
            print("candidate",result["Z"],"exo",result["exo"],"mismatch",result["mismatch"],flush=True)
    summary=[]
    for i in sorted({0,min(60,a.frames),min(120,a.frames),min(240,a.frames),a.frames}):
        frame=origin["frame"]+i
        shared=[r for r in results if r["exo"] is None or r["exo"]>frame]
        entry=dict(frame=frame,shared_exogenous=len(shared),different_exogenous=len(results)-len(shared),
                   true_A=base+truth[i]["Y"])
        for k in ("species","coarse","exact"):
            fits=[r for r in shared if r["mismatch"][k] is None or r["mismatch"][k]>frame]
            entry[k]=dict(Z=[r["Z"] for r in fits],A=sorted({r["at_by_frame"][i] for r in fits}))
        summary.append(entry)
    result=dict(origin=origin["frame"],true_Z=base,range=[a.lo,a.hi],summary=summary,results=results)
    (a.out/"report.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False))

if __name__=="__main__":
    main()
