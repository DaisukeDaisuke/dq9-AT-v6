"""Post-process a validation-only v9 instruction trace and full-render captures.
Do not use guest memory, function trace, or diagnostic lag labels as production inputs.
"""
import argparse
import collections
import csv
import json
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser()
    p.add_argument('capture', type=Path)
    p.add_argument('--baseline', type=Path)
    a = p.parse_args()
    root = a.capture
    rows = [json.loads(s) for s in (root/'timing.jsonl').read_text(encoding='utf-8').splitlines()]
    raw = [json.loads(s.removeprefix('CARDTRACE ')) for s in (root/'stderr.log').read_text(encoding='utf-8').splitlines() if s.startswith('CARDTRACE ')]
    if not raw:
        raise RuntimeError('No instruction trace; run instrumented v9 with DQ9_CARD_TRACE=1')
    starts, calls, initial = {}, [], None
    for e in raw:
        if e['event'] in ('entry','initial'):
            if e['id'] in starts: raise RuntimeError('duplicate entry')
            starts[e['id']] = e
        elif e['event'] == 'return':
            s = starts.pop(e['id'])
            if (s['lr'] & ~1) != e['pc'] or s['sp'] != e['sp']:
                raise RuntimeError('return mismatch')
            # NDS_exec increments currFrameCounter at the end; screenshot/status
            # uses the next counter. Convert trace frames to screenshot labels.
            if s['event']=='initial':
                initial=dict(id=e['id'],start_frame=None,end_frame=e['frame']+1,raw_start=None,raw_end=e['frame'],return_pc=hex(e['pc']),sp=hex(e['sp']))
            else:
                calls.append(dict(id=e['id'],start_frame=s['frame']+1,end_frame=e['frame']+1,
                                  raw_start=s['frame'],raw_end=e['frame'],return_pc=hex(e['pc']),sp=hex(e['sp'])))
    for i,s in starts.items():
        calls.append(dict(id=i,start_frame=s['frame']+1,end_frame=None,raw_start=s['frame'],raw_end=None,return_pc=hex(s['lr']&~1),sp=hex(s['sp'])))
    calls.sort(key=lambda c:c['id'])
    with (root/'card_calls.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(calls[0]));w.writeheader();w.writerows(([initial] if initial else [])+calls)
    by_frame={r['frame']:r for r in rows}
    updates=[y for x,y in zip(rows,rows[1:]) if y['loop']!=x['loop']]
    gaps=[]
    for x,y in zip(updates,updates[1:]):
        start,end=x['frame'],y['frame']
        if end-start<=2: continue
        overlap=[c for c in calls if c['start_frame']<=end and (c['end_frame'] is None or c['end_frame']>start)]
        covered={i for c in overlap for i in range(max(start+1,c['start_frame']),min(end,c['end_frame'] or end)+1)}
        gaps.append(dict(previous_update=start,next_update=end,gap=end-start,ticks=y['ticks'],true_ms=y['true_ms'],
                         card_calls=len(overlap),card_touched_frames=len(covered),call_ids=' '.join(str(c['id']) for c in overlap),
                         unique_images=len({(by_frame[i]['upper'],by_frame[i]['lower']) for i in range(start,end+1)})))
    with (root/'lag_intervals.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(gaps[0]));w.writeheader();w.writerows(gaps)
    lag_rows=[]
    for g in gaps:
        for i in range(g['previous_update']+1,g['next_update']+1):
            hits=[str(c['id']) for c in calls if c['start_frame']<=i and (c['end_frame'] is None or i<=c['end_frame'])]
            lag_rows.append(dict(frame=i,previous_update=g['previous_update'],next_update=g['next_update'],
                                 delayed_beyond_nominal=i>g['previous_update']+2,update=by_frame[i]['loop']!=by_frame[i-1]['loop'],
                                 identical_to_previous=all(by_frame[i][k]==by_frame[i-1][k] for k in ('upper','lower')),card_call_ids=' '.join(hits)))
    with (root/'lag_frames.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(lag_rows[0]));w.writeheader();w.writerows(lag_rows)
    # Show every abnormal interval: before, first delayed frame, middle, end, after.
    width,height=256,384
    def panel(frames,path):
        cols=5;cellw=width;cellh=height+25
        sheet=Image.new('RGB',(cols*cellw,((len(frames)+cols-1)//cols)*cellh),'#20252b')
        d=ImageDraw.Draw(sheet)
        for j,(i,label) in enumerate(frames):
            x=(j%cols)*cellw;y=(j//cols)*cellh
            im=Image.open(root/'images'/f'{i}.ppm').convert('RGB');sheet.paste(im,(x,y+25))
            d.text((x+5,y+5),f'{i}  {label}',fill='white')
        sheet.save(path)
    frames=[]
    for g in gaps:
        x,y=g['previous_update'],g['next_update']
        frames.extend([(x,'before'),((x+y)//2,'middle'),(x+3,'delayed'),(y,'update'),(min(y+2,rows[-1]['frame']),'after')])
        frames[-5:] = sorted(frames[-5:], key=lambda item:item[0])
    # Smaller groups for actual visual review instead of one excessively tall sheet.
    for k in range(0,len(gaps),4):
        panel(frames[k*5:(k+4)*5],root/f'lag-visual-{k//4+1}.png')
    for g in sorted(gaps,key=lambda g:g['gap'],reverse=True)[:2]:
        x,y=g['previous_update'],g['next_update']
        panel([(i,'CARD' if any(c['start_frame']<=i and (c['end_frame'] is None or i<=c['end_frame']) for c in calls) else '') for i in range(x,y+3)],root/f'lag-all-{x}-{y}.png')
    # Keep a contact sheet for the unusual in-field gap, as well as every lag frame.
    for g in gaps:
        if g['card_calls'] == 0:
            x,y=g['previous_update'],g['next_update']
            panel([(i,'late' if x+2<i<=y else '') for i in range(max(rows[1]['frame'],x-2),min(rows[-1]['frame'],y+3)+1)],root/f'no-card-{x}-{y}.png')
    baseline_equal=None
    if a.baseline:
        ref=[json.loads(s) for s in (a.baseline/'timing.jsonl').read_text(encoding='utf-8').splitlines()]
        baseline_equal=ref==rows
        if not baseline_equal: raise RuntimeError('instrumented and original v9 differ')
    summary=dict(frames=len(rows)-1,entries=len(calls),returns=len(calls)-len(starts)+int(initial is not None),open_calls=len(starts),initial_partial=initial,
                 multi_frame_calls=sum(c['end_frame'] is not None and c['start_frame']!=c['end_frame'] for c in calls),
                 gaps=len(gaps),gaps_with_card_calls=sum(g['card_calls']>0 for g in gaps),
                 delayed_frames=sum(r['delayed_beyond_nominal'] for r in lag_rows),baseline_equal=baseline_equal)
    (root/'card_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()