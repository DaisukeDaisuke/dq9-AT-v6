"""Validation path preparation (ROM+screenshots only; no truth input)."""
import argparse, json, os, sys
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run import resources
from rom.rom_assets import Assets
from player.minimap_vision import MapAdapter
from player.estimate import estimate
from player.observations import read_frames
from player.hypotheses import paths

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rom",type=Path);p.add_argument("screenshots",type=Path)
    p.add_argument("out",type=Path);p.add_argument("--count",type=int,required=True)
    p.add_argument("--truncate",type=int)
    a=p.parse_args()
    end=a.truncate if a.truncate is not None else a.count
    if not 1<=end<=a.count: raise ValueError("invalid prefix")
    a.out.mkdir()
    image_dir=a.out/"image_prefix";image_dir.mkdir()
    for i in range(1,a.count+1):
        f=a.screenshots/f"{i}.ppm"
        if not f.is_file(): raise FileNotFoundError(f)
        (image_dir/f.name).symlink_to(f.resolve())
    params=SimpleNamespace(clock=[0],offset=[0],lag=[3],height=[819],
                           phase=[0,1],tod=[0,1],active=[48,54,65],entry_draws=[0])
    assets=Assets(a.rom)
    r=estimate(assets,MapAdapter(assets),read_frames(image_dir))
    (a.out/"player.json").write_text(json.dumps(r),encoding="utf-8")
    paths(params,assets,r,a.out)
    if end<a.count:
        # Each path TSV has a row per frame, no header.
        for f in a.out.glob("p*.tsv"):
            f.write_text("\n".join(f.read_text(encoding="utf-8").splitlines()[:end])+"\n",encoding="utf-8")
    resources(a.rom,a.out/"rom")

if __name__=="__main__":
    main()