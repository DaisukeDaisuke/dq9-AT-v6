"""Manual visible boxes in the supplied MP4. Evaluation only, not birth labels."""
import json
from pathlib import Path
import sys
from collections import Counter

from validation.check_templates import iou


# Include the foggy corridor, obscured knight, torch, party, chest, medal,
# tiny distant slime, retreating back and cropped orange enemy. One per frame.
BOXES = {
    4760.33:(83,86,24,28,42), 4760.73:(83,113,17,33,60),
    4761.53:(83,172,44,42,59), 4761.80:(83,174,55,39,67),
    4762.13:(83,183,89,53,75),
    4763.53:(108,40,41,39,28), 4763.93:(108,36,63,40,34),
    4764.33:(108,44,89,45,38), 4764.80:(108,83,121,52,43),
    4771.60:(108,18,138,58,54),
    4766.27:(3,101,3,11,11), 4766.67:(3,101,13,11,11),
    4767.27:(3,101,16,11,11), 4768.07:(3,101,16,11,11),
    4768.53:(3,101,16,11,11), 4769.13:(3,101,16,11,11),
    4770.53:(3,101,16,11,11), 4773.67:(3,117,11,12,10),
    4774.00:(3,121,20,12,11), 4774.60:(3,120,44,14,12),
    4774.73:(3,120,50,14,12), 4775.47:(31,115,0,33,28),
}
NEGATIVE = (4757.6,4758.4,4759.4,4765.47,4772.6,4773.)


def check(rows):
    tp,fn,fp = Counter(),Counter(),Counter()
    wrong_map,unknown,missed = [],0,[]
    for pts in sorted([*BOXES,*NEGATIVE]):
        row = min(rows,key=lambda r:abs(r['pts']-pts))
        if abs(row['pts']-pts)>1/30+.0001:
            raise ValueError(f'missing frame at {pts}')
        if row['map']!='D04M02':
            wrong_map.append(pts)
        hits = [o for o in row['objects'] if o['species'] is not None]
        unknown += len(row['objects'])-len(hits)
        if pts in BOXES:
            sid,*box = BOXES[pts]
            match = next((h for h in hits if h['species']==sid and iou(h['xywh'],box)>=.3),None)
            if match:
                tp[sid] += 1
                hits.remove(match)
            else:
                missed.append(pts)
                fn[sid] += 1
        fp.update(o['species'] for o in hits)
    return dict(samples=len(BOXES)+len(NEGATIVE),tp=tp,fn=fn,fp=fp,unknown=unknown,
                missed=missed,wrong_map=wrong_map)


if __name__ == '__main__':
    with Path(sys.argv[1]).open(encoding='utf-8') as f:
        print(json.dumps(check([json.loads(line) for line in f])))
