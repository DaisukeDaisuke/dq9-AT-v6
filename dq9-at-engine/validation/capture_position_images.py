"""Validation-only screenshot generator. No actors, RAM, Lua or AT changes.

The v9 step response includes an AT counter; it is written only to an
independent audit file, never to the screenshot input directory.
"""
import argparse
import json
from pathlib import Path
import subprocess


def capture(exe,rom,movie,dst,out,frames,allow_crc_mismatch):
    exe,rom,movie,dst,out=map(lambda x:Path(x).resolve(),(exe,rom,movie,dst,out))
    out.mkdir(parents=True,exist_ok=False)
    images=out/"screenshots";images.mkdir()
    audit=out/"audit";audit.mkdir()
    meta=Path(str(dst)+".meta").read_text(encoding="utf-8").split()
    if meta[0]!="DQ9MOVIE2": raise ValueError("checkpoint metadata")
    cmd=[str(exe),str(rom),str(movie),"--restore",str(dst)]
    if meta[4]=="1": cmd+=["--seed",meta[5]]
    if allow_crc_mismatch: cmd+=["--allow-crc-mismatch"]
    with (audit/"stderr.log").open("w",encoding="utf-8") as err,(audit/"counter.jsonl").open("w",encoding="utf-8") as f:
        proc=subprocess.Popen(cmd,cwd=out,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,encoding="utf-8")
        def receive():
            while True:
                line=proc.stdout.readline()
                if not line: raise RuntimeError("v9 exited")
                if line.startswith("{"):
                    obj=json.loads(line)
                    if obj.get("ok") is False: raise RuntimeError(obj)
                    return obj
        def send(command):
            proc.stdin.write(command+"\n");proc.stdin.flush()
            return receive()
        try:
            start=receive()
            if start["frame"]!=int(meta[3]): raise ValueError("wrong checkpoint")
            for i in range(1,frames+1):
                r=send("step 1")
                if r["frame"]!=start["frame"]+i: raise RuntimeError("frame mismatch")
                send("screenshot "+str(images/f"{i}.ppm"))
                f.write(json.dumps({"frame":r["frame"],"atDraws":r["atDraws"],"atResets":r["atResets"]})+"\n")
            send("quit")
        finally:
            if proc.poll() is None: proc.terminate()
            proc.wait(timeout=10)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("exe","rom","movie","dst","out"): p.add_argument(k)
    p.add_argument("--frames",type=int,required=True)
    p.add_argument("--allow-crc-mismatch",action="store_true")
    a=p.parse_args()
    capture(a.exe,a.rom,a.movie,a.dst,a.out,a.frames,a.allow_crc_mismatch)