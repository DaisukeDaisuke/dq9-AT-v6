"""Manually annotated from v9 contact sheets before evaluating corrected weights.
Only clearly visible field monsters, excluding uncertain/clipped poses.
These are repeated observations, not independent monsters. No RAM/Lua.
"""
import json,pathlib
W={160620:[[56,126,34,24,27]],160640:[[56,95,49,23,28],[1,239,34,15,17]],160660:[[56,60,64,23,30],[1,220,44,14,17]],160680:[[56,16,81,25,29],[1,117,12,13,17],[1,199,60,15,15]],160700:[[1,95,27,15,16],[1,177,80,17,16]],160720:[[1,78,40,14,16],[1,163,103,19,17]],160740:[[1,54,58,15,15],[1,141,125,18,20]],160760:[[1,13,69,17,16],[1,91,142,21,21]],160780:[[1,31,160,24,23]],161120:[[32,192,95,17,37]],161140:[[32,128,101,25,31]],161160:[[32,70,115,31,25]],161180:[[32,17,122,28,43]],161220:[[56,221,117,26,41]],161240:[[56,164,130,27,44]],161260:[[56,100,142,27,44]],161280:[[56,29,150,28,41]]}
# scythe is included; exclude overlap at battle transition and clipped appearances.
E={191620:[[142,80,0,24,59]],191640:[[142,103,9,27,56]],191660:[[142,99,23,30,53]],191680:[[142,129,38,29,58]],191700:[[142,143,37,30,66]],193120:[[142,98,21,31,33]],193140:[[142,118,0,24,56]],193160:[[142,149,12,27,61]],193180:[[142,158,24,32,73]],193200:[[142,151,39,36,82]],193220:[[142,129,52,35,73]]}
rows=[dict(seq=s,frame=f,objects=objs,ignore=[],mode=mode) for s,mode,d in [(160000,'wollo',W),(190000,'elafita',E)] for f,objs in sorted(d.items())]
pathlib.Path(__file__).with_name('fresh_labels.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')