"""Image-only manual labels for fresh 600-frame checkpoint clips.
Reviewed native lower screen contact sheets, checked visible species against ROM atlas.
-1 = visible monster-like object whose species is not visually confirmed.
"""
import json,pathlib
objects={
    160060:[[1,30,157,21,19]],
    160120:[[56,163,56,18,30]],
    160180:[[56,27,61,21,29]],
    160240:[[57,231,26,25,47]],
    160300:[[57,116,35,19,44]],
    160360:[[63,215,61,24,31]],
    160420:[[63,87,63,23,34]],
    200120:[[-1,18,24,19,51]],
    200180:[[142,190,29,47,68]],
    200240:[[142,219,144,37,48]],
    200540:[[29,66,42,37,30]],
}
ignore={160360:[[0,72,9,37]],200060:[[113,119,20,35]],200180:[[0,117,9,21]],200540:[[244,148,12,44]]}
rows=[dict(seq=s,frame=f,objects=objects.get(f,[]),ignore=ignore.get(f,[]),mode='new') for s in (125000,140000,160000,200000) for f in range(s+60,s+600,60)]
pathlib.Path(__file__).with_name('new_labels.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')