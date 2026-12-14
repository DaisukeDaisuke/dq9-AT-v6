"""Small manual position audit; never used as detector input or an AT guard."""
import json
from pathlib import Path
import sys

import numpy as np

# Bottom DS native pixels, rough visible boxes. Separate from template cuts.
BOXES = {
    4729: (36,35,18,22), 4729.5: (30,61,23,27),
    4730: (31,94,27,32), 4730.5: (19,149,31,34),
    4733: (150,29,18,17), 4733.5: (161,34,21,26),
    4734: (172,65,24,27), 4734.5: (194,109,26,29), 4735: (224,155,32,37),
}


def iou(a,b):
    x,y,w,h = a
    u,v,r,s = b
    common = max(0,min(x+w,u+r)-max(x,u))*max(0,min(y+h,v+s)-max(y,v))
    return common/(w*h+r*s-common)


def check(rows):
    errors = []
    fp = 0
    for pts in sorted(set(BOXES) | {4727,4728,4731,4732,4736,4737,4738}):
        row = min(rows,key=lambda r:abs(r['pts']-pts))
        if abs(row['pts']-pts) > 1/30 + .0001:
            raise ValueError(f'missing frame at {pts}')
        hits = row['objects']
        fp += len(hits)
        if pts not in BOXES:
            continue
        truth = BOXES[pts]
        best = max((h for h in hits if h['species']==10),key=lambda h:iou(h['xywh'],truth),default=None)
        if best and iou(best['xywh'],truth) >= .3:
            x,y,w,h = truth
            errors.append(float(np.linalg.norm(np.subtract(best['foot'],[x+w/2,y+h]))))
            fp -= 1
    outdoor = [r for r in rows if r['map'] in ('F05','F06')]
    return dict(samples=len(rows), outdoor=len(outdoor), tp=len(errors), fp=fp, fn=len(BOXES)-len(errors),
                median_foot_px=float(np.median(errors)) if errors else None,
                **{k:np.percentile([r[k] for r in outdoor],[50,95,100]).tolist()
                   for k in ('match_ms','work_ms')})


if __name__ == '__main__':
    print(json.dumps(check([json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()])))
