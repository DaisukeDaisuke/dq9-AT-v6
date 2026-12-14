"""Manual visible boxes on qJJclQfjXu8, for evaluation only (chapters 63/65).

Frame i is 4701 + (8 + 20*i)/60 s outdoors or 4832 + 1/3 + i after battle.
A run is a visible streak, NOT an assertion of individual identity or birth.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from validation.check_templates import iou


# Species, first sample, consecutive rough visible xywh in the lower DS screen.
RUNS = (
    (51, 8, [(20,16,21,19), (61,7,19,23), (90,5,19,25), (124,10,18,22),
             (156,9,19,23), (193,4,16,21), (223,1,14,18)]),
    (51, 9, [(31,144,28,42), (90,131,27,35), (151,124,27,33), (213,127,32,42)]),
    (78, 19, [(0,126,17,44), (55,118,22,45), (110,111,23,44), (165,103,22,44), (212,98,26,43)]),
    (78, 30, [(7,14,22,27), (34,14,24,27), (74,14,23,27), (111,14,22,27), (148,14,20,27), (184,13,17,28)]),
    (78, 31, [(44,136,23,54), (105,136,24,54), (168,136,22,54), (229,136,27,53)]),
    (78, 41, [(243,82,13,43), (237,82,19,43), (228,82,20,43), (216,82,20,44), (207,84,20,43)]),
    (51, 57, [(0,76,12,26), (0,102,30,37), (21,125,32,40), (54,161,31,31)]),
    (10, 61, [(0,68,10,23), (3,84,24,30), (26,113,26,29), (47,128,31,39), (64,171,34,21)]),
    (88, 68, [(0,21,16,15), (0,16,34,37), (0,35,39,39), (0,46,49,42), (10,62,59,55),
              (22,84,66,60), (35,108,76,69), (42,146,86,46)]),
    (10, 81, [(43,13,7,13), (42,25,7,13), (37,23,17,23), (33,40,21,24), (31,58,23,25),
              (31,85,23,26), (28,100,31,35), (20,143,30,34)]),
    (10, 95, [(146,22,17,14), (155,34,16,17), (161,32,20,25), (168,55,22,24),
              (176,74,24,29), (191,105,27,28), (211,133,34,35), (234,177,22,15)]),
)
# Only fragments at the left/right border; no species or box claim.
FRAGMENTS = {30: (0,155,12,25), 40: (249,85,7,39)}


# Different segment of the SAME recording. Include fades, cropped bodies,
# occlusion, switches and camera pans; one sample per second for 70 seconds.
POST = (
    (108, 2, [(12,36,48,35), (0,123,45,44)]),
    (108, 5, [(133,28,42,28), (154,75,38,35), (116,168,52,24)]),
    (83, 8, [(81,6,33,44), (53,49,50,61), (33,151,60,41)]),
    (83, 14, [(134,0,37,47), (46,28,33,55), (0,93,32,54)]),
    (31, 19, [(194,0,20,31), (119,48,24,27), (4,89,26,34)]),
    (31, 23, [(165,15,25,34), (73,56,22,30)]),
    (31, 29, [(170,0,20,22), (94,56,23,28)]),
    (31, 43, [(101,42,16,24), (131,33,19,26), (246,19,10,23), (0,103,55,75), (150,85,26,36)]),
    (108, 49, [(67,22,35,27), (155,46,38,36)]),
    (83, 52, [(0,159,48,33), (23,47,53,63), (49,0,40,46)]),
    (31, 56, [(29,95,38,59), (50,34,31,38), (212,34,17,23)]),
    (3, 62, [(151,139,19,18)]),
    (83, 64, [(0,30,33,44), (77,17,30,60), (170,41,30,61), (134,96,54,87), (65,142,54,50)]),
)


def check(rows, post=False):
    ref = defaultdict(list)
    runs, fragments = (POST, {51:(247,105,9,12)}) if post else (RUNS, FRAGMENTS)
    for species, start, boxes in runs:
        for i, box in enumerate(boxes, start):
            ref[i].append((species, start, box))
    tp, fn, fp = Counter(), Counter(), Counter()
    detected, used = set(), set()
    missing, extra = [], []
    unknown = ignored = joint = 0
    count = 70 if post else 114
    confirmed = {t for r in rows for t in r.get('shrine_sightings',[])}
    for i in range(count):
        pts = 4832 + 1/3 + i if post else 4701 + (8 + 20*i)/60
        r = min(rows, key=lambda row: abs(row['pts']-pts))
        if abs(r['pts']-pts) > 1e-5:
            raise ValueError(f'missing sample {i}: {pts}')
        hits = [h for h in r['objects'] if h['species'] is not None]
        unknown += len(r['objects'])-len(hits)
        tracks = confirmed if post else (r.get('at') or {}).get('tracks', [])
        matched = 0
        for sp, start, box in ref[i]:
            h = max((h for h in hits if h['species']==sp), key=lambda h: iou(h['xywh'],box), default=None)
            if h and iou(h['xywh'],box) >= .3:
                hits.remove(h)
                matched += 1
                tp[sp] += 1
                detected.add(start)
                if h['track'] in tracks:
                    used.add(start)
            else:
                fn[sp] += 1
                missing.append((i, start))
        joint += matched == 2
        for h in hits:
            if i in fragments and iou(h['xywh'],fragments[i]) > 0:
                ignored += 1
                continue
            fp[h['species']] += 1
            extra.append((i,h['track']))
    result = dict(samples=count, positive_frames=sum(bool(v) for v in ref.values()),
                paired_frames=sum(len(v)==2 for v in ref.values()), paired_hits=joint,
                tp=tp, fn=fn, fp=fp, unknown=unknown, ignored=ignored, missed=missing, extra=extra,
                detected_runs=sorted(detected))
    result['runs_with_confirmed_track' if post else 'runs_in_at'] = sorted(used)
    return result


if __name__ == '__main__':
    with Path(sys.argv[1]).open(encoding='utf-8') as f:
        print(json.dumps(check(list(map(json.loads, f)), post='--post' in sys.argv[2:])))
