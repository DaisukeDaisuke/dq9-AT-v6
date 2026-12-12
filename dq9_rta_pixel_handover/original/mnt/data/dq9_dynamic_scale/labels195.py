"""Manual 1-second visual labels, from v9 native RGB contact sheets.
Only field-visible monsters; partially hidden objects uncertain -> ignore.
Battle bottom-screen commands are negatives (not battle-top-screen monsters).
"""
import json
from pathlib import Path
# Scythe is part of the visible body rectangle, including the blade.
boxes={196740:[143,108,75,49],196860:[140,100,33,43],196920:[140,99,39,44],196980:[140,99,32,42],197040:[124,94,55,47],197100:[69,123,57,53],197400:[0,129,63,49],197460:[78,66,60,68]}
ignored={196680:[[168,144,88,48]],196800:[[138,99,41,49]],197160:[[0,157,35,35]]}
rows=[dict(seq=195000,frame=f,objects=[[142,*boxes[f]]] if f in boxes else [],ignore=ignored.get(f,[]),mode='elafita' if 195920<=f<197520 else 'ui_or_transition') for f in range(195060,198601,60)]
Path(__file__).with_name('visual195000.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')