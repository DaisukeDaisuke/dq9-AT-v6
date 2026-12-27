"""Find east -> west passages by title in a full recording, then run the pin DAG.

No per-recording cut list, review patches, or inferred seed. The coarse index
nominates clips only. Require full-resolution-in-time confirmation of the route
before using a ROM transfer. Each separate passage is a new conditional query.
"""
import argparse
import json
from math import ceil, floor
from pathlib import Path
import subprocess
from time import monotonic

import cv2 as cv
import numpy as np

from consumers import ordinary_profiles
from field import Unresolved
from field_slide import Slide, Support
from map_load import MapLoads
from player.movement import Motion
from reaction import load_behaviours
from run import resources
from shrine import Tape, numbers
from .first_walk import Survey
from .map_index import index
from .pin_passage import field_inputs, leg
from .seeded_passage import RUNS, SEEDS, bits_of, handoff


ROUTE = ('F05','F06')


def windows(visits):
    # F06 shares its title with other fields. Never use the text alone as
    # proof. The pair is only a cheap way to limit expensive re-decodes.
    east = None
    for hit in visits:
        if 'F06' in hit['keys'] and east and 0 < hit['first']-east['last'] <= 20:
            yield max(0, floor(east['first'])-16), ceil(hit['first'])+21, hit['first']
        east = hit if 'F05' in hit['keys'] else None


def decode(video, start, stop):
    cmd = ['ffmpeg','-v','error','-ss',str(start),'-threads','2','-i',str(video),
           '-t',str(stop-start),'-an','-vf','crop=iw:iw*3/8:0:0,scale=512:192:flags=area,fps=30',
           '-pix_fmt','bgr24','-f','rawvideo','-']
    data = subprocess.check_output(cmd)
    if not data:
        raise Unresolved('empty_clip')
    return np.frombuffer(data,np.uint8).reshape(-1,192,512,3)


def recording(video, seed):
    for key, ident in RUNS.items():
        if video.stem.endswith('['+ident+']'):
            if seed is not None and seed != SEEDS[ident]:
                raise ValueError('seed conflicts with the supplied recording ID')
            return key, SEEDS[ident]
    # D-uw is calibration data, but has no supplied seed.
    return ('D-uw' if video.stem.endswith('[D-uw5B9n3_8]') else None), seed


def confirm(transitions, start, anchor):
    names = [k for k,_ in transitions]
    if 'F06' not in names:
        raise Unresolved('no_west_map_match')
    n = names.index('F06')
    if not n or names[n-1] != 'F05':
        raise Unresolved('no_east_to_west')
    west = transitions[n][1]
    if not -0.5 <= anchor-(start+west/30) <= 20:
        raise Unresolved('different_west_visit')
    return west, n >= 2 and names[n-2] == 'M03'


def run_clip(args, row, survey, key, seed, models, atlas, *, review=None):
    start, stop, anchor = row['window']
    frames = decode(args.video,start,stop)
    try:
        transitions, fields = survey.read(key,frames,read_player=False,selected=args.maps)
    except ValueError as e:
        if str(e) != 'unexpected field re-entry':
            raise
        raise Unresolved('ambiguous_reentry') from e
    row['recognized'] = [(k,round(start+f/30,3)) for k,f in transitions]
    west, linked = confirm(transitions,start,anchor)
    if not linked:
        # For instance a Zoom arrival is not the M03 warp. No substitution of
        # the centre of the first pin for the unknown east entry position.
        fields.pop('F05',None)
    if not fields:
        raise Unresolved('unconfirmed_east_entry')
    if seed is None:
        raise Unresolved('missing_seed')
    row['origin'] = next(iter(fields))
    data = field_inputs(survey,frames,fields,west+540)
    axes = {}
    if args.mode == 'hybrid':
        from .edge_axes import EdgeAxes
        for name, (_, spots) in data.items():
            axes[name] = EdgeAxes(frames[:,:,256:], spots)
    history = {}
    if args.edge_history:
        from .edge_history import EdgeHistory
        for name, samples in fields.items():
            history[name] = EdgeHistory(frames[:,:,256:], samples[0].f)
    del frames
    root = Support(((1<<args.window)-1)<<args.lower)
    for name, (cues,spots) in data.items():
        model = models[name]
        src,dest = ('M03','F06') if name == 'F05' else ('F05','D04')
        entry, = (e for e in survey.assets.entries[name] if e['source']==src)
        box = atlas.walk_edges[name+'>'+dest]['exit_box_q12']
        rows,report,_ = leg(args,model,cues,spots,survey.assets,name,entry,root,box,
                            probe_profiles=args.profiles, dag_edge=args.dag_edge,
                            images=history.get(name), axes=axes.get(name))
        f = report['cuts'][-1]['f']
        row[name] = dict(status=report['status'], through=round(start+f/30,3),
                         cuts=[(c['f'], c['count']) for c in report['cuts']])
        if 'queries' in report:
            row[name]['queries'] = report['queries']
        if not rows:
            row.update(status='CONTRADICTION', failed=name)
            if 'probe' in report:
                row['probe'] = report['probe']
            return
        if name=='F05' and 'F06' in data:
            root = handoff(model,rows,atlas.load('F06').draws)
    current = bits_of(rows)
    # Only refine at the terminal west cut. The old review command needs
    # the unmodified first pass as its control, not an already reduced set.
    if args.requery and review is None and name == 'F06':
        from .requery import refine
        row['before_requery'] = current.bit_count()
        current, row['requery'] = refine(model, rows, report, spots, axes[name], args.anchor)
        if not current:
            row.update(status='CONTRADICTION', failed=name, failed_stage='requery')
            return
    row.update(status='SUPPORTED', count=current.bit_count(), current=list(numbers(current)))
    # Optional retrospective validation. Do not change the published solution.
    if review is not None and name == 'F06':
        try:
            row['review'] = review(model, rows, report, spots, axes[name], args.anchor)
        except Unresolved as exc:
            row['review'] = dict(status='UNRESOLVED', reason=str(exc))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom','enc','dev','video','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--maps',nargs='+',choices=ROUTE,default=ROUTE)
    p.add_argument('--index',type=Path,help='optional cached output of map_index on this video')
    p.add_argument('--fps',type=float,help='dense title scan instead of key pictures')
    p.add_argument('--seed',type=lambda s:int(s,0),help='required for AT on unknown recordings')
    p.add_argument('--window',type=int,default=60000)
    p.add_argument('--lower',type=int,default=0)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--hybrid-edge', dest='mode', action='store_const', const='hybrid',
                      help='hybrid edge measurements and west occupancy requery (default)')
    mode.add_argument('--dag-edge', dest='mode', action='store_const', const='dag',
                      help='compare with the original DAG edge policy')
    mode.add_argument('--legacy', dest='mode', action='store_const', const='legacy',
                      help='compare with full position measurements even at the edges')
    mode.add_argument('--probe', dest='mode', action='store_const', const='probe',
                      help='run the legacy policy and diagnose the first failed cut')
    p.set_defaults(mode='hybrid')
    p.add_argument('--edge-history',action='store_true',help='also test earlier visible patches in either edge mode')
    p.add_argument('--no-requery', action='store_true', help='compare with the first-pass hybrid result only')
    args = p.parse_args(argv)
    args.dag_edge = args.mode in ('hybrid', 'dag')
    args.requery = args.mode == 'hybrid' and 'F06' in args.maps and not args.no_requery
    if args.no_requery and args.mode != 'hybrid':
        p.error('--no-requery applies to the hybrid policy only')
    if args.edge_history and not args.dag_edge:
        p.error('--edge-history cannot be used with --legacy or --probe')
    args.maps = tuple(k for k in ROUTE if k in args.maps)
    args.width,args.beam,args.anchor = 8,48,48
    if (args.window<=0 or args.lower<0 or (args.index and args.fps is not None) or
            (args.seed is not None and not 0 <= args.seed < 1<<32)):
        p.error('invalid AT window or competing title sources')
    return args


def main(*, review=None):
    args = parse_args()
    if review is not None and (args.mode != 'hybrid' or 'F06' not in args.maps):
        raise SystemExit('Retrospective review requires hybrid mode including F06')
    args.profiles = ordinary_profiles(args.rom,0) if args.mode == 'probe' else None
    cv.setNumThreads(1)
    key,seed = recording(args.video,args.seed)
    scan = (json.loads(args.index.read_text()) if args.index else
            index(args.rom,args.video,ROUTE,args.fps))
    if (scan['video']!=args.video.name or scan['bytes']!=args.video.stat().st_size or
            not set(ROUTE)<=set(scan['targets'])):
        p.error('wrong recording or missing route titles in index')
    result = dict(scan=scan, offline=True, certified=False, maps=args.maps, seed=seed,
                  diagnostic_probe=args.mode == 'probe',
                  window=[args.lower,args.lower+args.window-1], passages=[])
    if args.dag_edge:
        result.update(dag_edge=True, edge_history=args.edge_history)
        if args.mode == 'hybrid':
            result['hybrid_edge'] = True
        if args.requery and review is None:
            result['occupancy_edge'] = True
    args.out.parent.mkdir(parents=True,exist_ok=True)
    survey = Survey(args.rom,args.enc,args.dev)
    atlas = MapLoads(args.rom)
    models = {}
    if seed is not None:
        tape = Tape(seed,args.lower+args.window+20000)
        maps = resources(args.rom,[20005,20006])
        rules = load_behaviours(args.rom)
        for name in args.maps:
            models[name] = Slide(tape,*maps[20000+int(name[1:])],rules,
                                 motion=Motion(survey.assets),budget=16384)
    for window in windows(scan['visits']):
        row = dict(window=window)
        begin = monotonic()
        try:
            run_clip(args,row,survey,key,seed,models,atlas,review=review)
        except Unresolved as exc:
            row.update(status='UNRESOLVED',reason=str(exc))
        row['seconds'] = round(monotonic()-begin,3)
        result['passages'].append(row)
        print(window,row['status'],row.get('count',row.get('reason',row.get('failed'))),
              row['seconds'],flush=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
