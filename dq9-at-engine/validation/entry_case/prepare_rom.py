"""Extract the three local resources used by check_field with the repository readers."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser()
for key in ('engine', 'rom', 'out'):
    p.add_argument(key, type=Path)
a = p.parse_args()
sys.path.insert(0,str(a.engine.resolve()))
from rom.rom_assets import nitro

rom = a.rom.read_bytes()
files = nitro(rom)
def read(path):
    start,end = files[path]
    return rom[start:end]

members = dict(json.loads(subprocess.check_output(
    ['node',str(a.engine/'rom/gp2_bridge.cjs')],input=read('data/pack_lv5/path.gp2'))))
a.out.mkdir(parents=True,exist_ok=False)
for name in ('encfld.bin','fld_mons_data.bin'):
    (a.out/name).write_bytes(read('data/prm/'+name))
(a.out/'F01P00.bin').write_bytes(base64.b64decode(members['F01P00.bin']))
