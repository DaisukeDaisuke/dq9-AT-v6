"""Optional cross-check against the supplied map and monster CSVs, not live inputs."""
import argparse
import csv
from pathlib import Path
import re

import numpy as np

from rom.rom_assets import nitro, script


def table(path, key, base):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return {int(row[key],base):row for row in csv.DictReader(f) if row[key]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom','bank','maps','monsters'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    maps = table(args.maps,'zone_id',10)
    monsters = table(args.monsters,'ID',16)
    rom = args.rom.read_bytes()
    a,b = nitro(rom)['data/map/maplist9.bin']
    names = {v[0]:(v[4],v[2]) for op,v in script(rom[a:b]) if op==103}
    for zone in (20005,20006,7400,7401,7402,7403):
        row = maps[zone]
        if names[zone] != (row['map_code'],row['display_name_jp']):
            raise ValueError(f'map mismatch: {zone}')
        print(zone,*names[zone])
    with np.load(args.bank) as bank:
        for sid,stem,name in bank['catalog']:
            row = monsters[int(sid)]
            plain = re.sub(r'\[([^/]+)/[^\]]+\]',r'\1',name)
            if (stem,plain) != (row['Model ID'],row['Japanese']):
                raise ValueError(f'monster mismatch: {sid}')
            print(sid,stem,plain)


if __name__ == '__main__':
    main()
