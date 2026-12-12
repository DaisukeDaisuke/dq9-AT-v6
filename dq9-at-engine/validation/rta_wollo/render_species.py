"""Render all ROM-eligible field species, without emulator or teacher images."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'dq9_rta_pixel_handover' / 'original' /
                       'mnt' / 'data' / 'dq9_dynamic_teacher' / 'renderer'))


def main():
    import cv2
    import numpy as np
    from extract import extract, map_species
    from render import materials, raster
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rom')
    p.add_argument('out', type=Path)
    p.add_argument('--zone', type=int, default=20001)
    a = p.parse_args()
    species, tables = map_species(a.rom, a.zone)
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for sid, name, _, v, t, billboard, pose, uv, mi, bmd in extract(a.rom, species, False):
        mats = materials(bmd)
        for yaw in range(8):
            image = raster(v, t, uv, mi, mats, yaw * np.pi / 4, np.deg2rad(35))
            if not image.size or not cv2.imwrite(str(a.out / f'{sid}-{yaw}.png'), image):
                raise RuntimeError(f'render failed: {sid}/{yaw}')
        rows.append(dict(species=sid, name=name, triangles=len(t), billboard=billboard, pose=pose))
    if {r['species'] for r in rows} != species:
        raise RuntimeError('incomplete ROM species set')
    (a.out / 'meta.json').write_text(json.dumps(dict(tables=tables, species=rows),
                                             ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
