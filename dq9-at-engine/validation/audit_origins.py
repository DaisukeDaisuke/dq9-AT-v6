"""v9 diagnostic only. Compare hypotheses at two DISTINCT initialization points."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor


def run(a,z,late):
    with TemporaryDirectory() as tmp,subprocess.Popen(
        [a.exe,a.rom,a.movie,"--seed","194290","--restore",a.dst,"--allow-crc-mismatch"],
        cwd=tmp, text=True,encoding="utf-8",stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        def request(cmd=None):
            if cmd:
                p.stdin.write(cmd+"\n")
                p.stdin.flush()
            for line in p.stdout:
                if line.startswith("{"):
                    data=json.loads(line)
                    if not data.get("ok"):
                        raise RuntimeError(data)
                    return data
            raise RuntimeError("emulator exited")
        try:
            start=request()
            if (start["frame"],start["atDraws"])!=(98800,2325):
                raise ValueError("wrong checkpoint")
            request("render 1")
            delta=z-2332
            if late:
                request("step 80")
            request(f"at-shift {delta & 0xffffffff}")
            states={}
            changes=[]
            last=None
            state=194290
            count=0
            for f in range(98881 if late else 98801,99831):
                s=request("step 1")
                if s["frame"]!=f or s["renderedFrame"]!=f or s["atResets"]!=start["atResets"]:
                    raise ValueError("unexpected frame or reset")
                at=s["atDraws"]+delta
                while count<at:
                    state=(state*0x41c64e6d+0x3039)&0xffffffff
                    count+=1
                if state!=s["at"] or count!=at:
                    raise ValueError("counter and raw LCG disagree")
                if at!=last:
                    changes.append([f,at])
                    last=at
                if f in (98880,99532,99620,99752,99823):
                    states[f]=at
            return dict(Z=z,shift_frame=98880 if late else 98800,AT=states,changes=changes)
        finally:
            if p.poll() is None:
                request("quit")


def main():
    p=argparse.ArgumentParser()
    for name in ("exe","rom","movie","dst","out"):
        p.add_argument(name,type=lambda s:Path(s).resolve())
    p.add_argument("results",nargs="+",type=Path)
    a=p.parse_args()
    zs=set()
    for path in a.results:
        d=json.loads(path.read_text(encoding="utf-8"))
        for c in d["cases"]:
            if c["matches"]!=len(d["observations"]):
                continue
            mask=int(c["Z_mask_hex"],16)
            while mask:
                low=mask&-mask
                zs.add(d["lo"]+low.bit_length()-1)
                mask^=low
    with ThreadPoolExecutor(max_workers=3) as pool, a.out.open("x",encoding="utf-8") as out:
        jobs=[pool.submit(run,a,z,late) for z in sorted(zs) for late in (False,True)]
        for job in jobs:
            print(json.dumps(job.result()),file=out,flush=True)


if __name__=="__main__":
    main()
