"""v9-only counterfactual validation. Full continuous rendering of both screens.
Pass the original story-98800.dst (default) or a saved 98880 origin.
"""
import argparse, hashlib, json, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ["exe","rom","movie","dst"]:
        ap.add_argument(k,type=lambda s:Path(s).resolve())
    a=ap.parse_args()
    def single(z):
        cmd=[a.exe,a.rom,a.movie,"--restore",a.dst,"--seed","194290","--allow-crc-mismatch"]
        with TemporaryDirectory() as folder,subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding="utf-8",cwd=folder) as p:
            def get(c=None):
                if c:
                    p.stdin.write(c+"\n")
                    p.stdin.flush()
                for line in p.stdout:
                    if line.startswith("{"):
                        data=json.loads(line)
                        if data.get("ok") is False:
                            raise RuntimeError(data)
                        return data
                raise RuntimeError("no response")
            try:
                start=get()
                base=start["frame"]
                assert (base,start["atDraws"]) in ((98800,2325),(98880,2332))
                offset=z-2332
                get(f"at-shift {offset & 0xffffffff}")
                get("render 1")
                frames={}
                state=194290
                count=0
                h=hashlib.sha256()
                for f in range(base+1,100350):
                    s=get("step 1")
                    assert s["frame"]==s["renderedFrame"]==f and s["atResets"]==start["atResets"]
                    at=s["atDraws"]+offset
                    while count<at:
                        state=(state*0x41c64e6d+0x3039)&0xffffffff
                        count+=1
                    assert state==s["at"] and count==at
                    get("screenshot now.ppm")
                    data=(Path(folder)/"now.ppm").read_bytes()
                    assert len(data)==294927 and data.startswith(b"P6")
                    if f<=99532:
                        h.update(data)
                    frames[f]=(hashlib.sha256(data).digest(),at)
                get("quit")
                return frames,h.hexdigest()
            finally:
                if p.poll() is None:
                    p.terminate()
    zs=(2332,1860,4792)
    with ThreadPoolExecutor(3) as pool:
        all_rows=dict(zip(zs,pool.map(single,zs)))
    ref=all_rows[2332][0]
    for z,(rows,digest) in all_rows.items():
        print(json.dumps(dict(start=min(rows)-1,at_98880=rows.get(98880,(None,z))[1],
              at_99532=rows[99532][1],sha256_through_99532=digest,
              first_pixel_difference=next((f for f in rows if rows[f][0]!=ref[f][0]),None),
              first_Y_difference=next((f for f in rows if rows[f][1]-z!=ref[f][1]-2332),None))))
if __name__=="__main__":
    main()
