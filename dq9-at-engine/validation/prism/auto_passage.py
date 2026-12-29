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
from tempfile import TemporaryFile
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
from .east_entry import identify
from .first_walk import Survey
from .map_index import index
from .pin_passage import field_inputs, leg
from .route_chain import continue_route, hall_frames, project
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


def shrine_visit(mode, ordinal, visits, anchor):
    # visits contains video timestamps and ROM title matches (map_index.visits).
    # Never promote a later window because an earlier DAG failed, or use a
    # future title to select a load. A filtered index may start at a revisit.
    if ordinal:
        return 'unknown'
    if mode == 'auto' and any(v['first'] < anchor and any(k.startswith('D04') for k in v['keys'])
                              for v in visits):
        return 'unknown'
    return mode


def decoder(video, start, stop=None):
    duration = [] if stop is None else ['-t', str(stop-start)]
    return ['ffmpeg','-v','error','-ss',str(start),'-threads','2','-i',str(video),
            *duration,'-an','-vf','crop=iw:iw*3/8:0:0,scale=512:192:flags=area,fps=30',
            '-pix_fmt','bgr24','-f','rawvideo','-']


def decode(video, start, stop):
    data = subprocess.check_output(decoder(video, start, stop))
    if not data:
        raise Unresolved('empty_clip')
    return np.frombuffer(data,np.uint8).reshape(-1,192,512,3)


def hall_clip(survey, video, start, cut, limit):
    # Keep a single fps filter/phase through the transfer and the whole room.
    # Spool for random access by the marker, matcher and 30 Hz pulse passes.
    shape = (192, 512, 3)
    size = 192 * 512 * 3
    with TemporaryFile() as cache, subprocess.Popen(decoder(video, start), stdout=subprocess.PIPE) as proc:
        def pictures():
            while data := proc.stdout.read(size * 30):
                if len(data) % size:
                    raise Unresolved('incomplete_hall_frame')
                cache.write(data)
                yield from np.frombuffer(data, np.uint8).reshape(-1, *shape)
            if proc.wait():
                raise Unresolved('hall_decode_failed')

        try:
            route, points = hall_frames(survey, pictures(), cut, limit)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.communicate()  # drain pending packets before closing the pipe
        cache.flush()
        frames = np.memmap(cache, np.uint8, 'r', shape=(max(points)+1, *shape))
        return frames, route, points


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
    west, town = confirm(transitions,start,anchor)
    if args.town_only and not town:
        fields.pop('F05', None)
        if not fields:
            raise Unresolved('unconfirmed_east_entry')
    if 'F05' in fields:
        first = next(f for k, f in transitions if k == 'F05')
        east, evidence = identify(survey, frames, first, town)
        row['entry'] = dict(**evidence, rom=east)
    if seed is None:
        raise Unresolved('missing_seed')
    row['origin'] = next(iter(fields))
    beam = row.get('entry', {}).get('landing')
    data = field_inputs(survey,frames,fields,west+540,landing=beam,origin=args.touch_origin)
    if beam is not None:
        row['entry']['motion_from'] = data['F05'][0][0].f
    if args.east_display_clock:
        from .display_clock import read
        cues = data['F05'][0]
        row['entry']['cadence'] = read(args.video, start, cues[0].f, cues[-1].f)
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
    solve_fields(args, row, survey, models, atlas, data, axes, history, review, args.east_first)
    if (not args.east_first and not args.town_only and args.mode == 'hybrid' and review is None
            and row.get('failed') == 'F05' and (not args.strict_east or args.hall_bank)):
        # Keep the strict failure. The conditional pass may need to go back
        # before the failed update if a touch ray was bound to a prior spot.
        label = 'first_position_control' if args.strict_east else 'axis_retry'
        trial = row[label] = {k:row[k] for k in ('window','entry','origin','shrine_visit') if k in row}
        retry = None
        if not args.strict_east:
            from .axis_retry import AxisRetry
            trial.update(conditional=True, measurements=[])
            retry = AxisRetry(axes['F05'].frames, trial['measurements'], origin=args.touch_origin)
        try:
            solve_fields(args, trial, survey, models, atlas, data, axes, history, None,
                         args.strict_east, axis_retry=retry)
        except Unresolved as exc:
            trial.update(status='UNRESOLVED', reason=str(exc))


def solve_fields(args, row, survey, models, atlas, data, axes, history, review, east_first, *, axis_retry=None):
    start = row['window'][0]
    root = Support(((1<<args.window)-1)<<args.lower)
    for name, (cues,spots) in data.items():
        model = models[name]
        if name == 'F05':
            entry, dest = row['entry']['rom'], 'F06'
        else:
            entry, = (e for e in survey.assets.entries[name] if e['source']=='F05')
            dest = 'D04'
        box = atlas.walk_edges[name+'>'+dest]['exit_box_q12']
        rows,report,last = leg(args,model,cues,spots,survey.assets,name,entry,root,box,
                            probe_profiles=args.profiles, dag_edge=args.dag_edge,
                            images=history.get(name), axes=axes.get(name),
                            geometry='first' if name == 'F05' and east_first else 'all',
                            axis_retry=axis_retry if name == 'F05' else None,
                            cadence=row['entry'].get('cadence') if name == 'F05' else None)
        f = report['cuts'][-1]['f']
        row[name] = dict(status=report['status'], through=round(start+f/30,3),
                         cuts=[(c['f'], c['count']) for c in report['cuts']])
        if args.save_support:
            row[name]['cut_support'] = [c['bits'] for c in report['cuts']]
        if 'queries' in report:
            row[name]['queries'] = report['queries']
        if args.party_size > 1:
            from .party_spots import measured
            row[name]['possible_companions'] = report['stats']['possible_companions']
            spots = measured(spots, row[name]['possible_companions'])
        if not rows:
            row.update(status='CONTRADICTION', failed=name)
            if last:
                row['last_supported'] = dict(map=name, f=report['cuts'][-2]['f'],
                                             count=bits_of(last).bit_count(),
                                             retrospective=project(last) if 'handoff' in row else {})
            if 'probe' in report:
                row['probe'] = report['probe']
            return
        if name=='F05' and 'F06' in data:
            loads = atlas.load('F06').draws
            root = handoff(model,rows,loads)
            row['handoff'] = dict(loads=loads, west_entry_count=root.bits.bit_count())
    current = bits_of(rows)
    # Only refine at the terminal west cut. The old review command needs
    # the unmodified first pass as its control, not an already reduced set.
    if args.requery and review is None and name == 'F06':
        from .requery import refine
        row['before_requery'] = current.bit_count()
        current, row['requery'], rows = refine(model, rows, report, spots, axes[name], args.anchor,
                                               keep_paths=True)
        if not current:
            row.update(status='CONTRADICTION', failed=name, failed_stage='requery')
            return
    if 'handoff' in row:
        row['retrospective'] = project(rows)
    row.update(status='SUPPORTED', count=current.bit_count(), current=list(numbers(current)))
    if args.hall_bank:
        try:
            continue_route(args, row, survey, atlas, models, rows, report, entry, box, args.matcher, hall_clip)
        except Unresolved as exc:
            row.setdefault('hall', {}).update(status='UNRESOLVED', reason=str(exc))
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
    p.add_argument('--hall-bank',type=Path,help='continue both fields to D04M02 with a ROM template bank')
    p.add_argument('--shrine-visit', choices=('auto', 'first', 'unknown'), default='auto',
                   help='first window only: assume first visit on the initial town walk (auto), '
                        'assert first visit, or leave story unknown; later windows stay unknown')
    p.add_argument('--hall-horizon', type=int, metavar='FRAMES',
                   help='stop at this 30 Hz offset (positive multiple of 3); default: first hall break')
    p.add_argument('--hall-first-only', action='store_true',
                   help='only run the old first-per-species hall control, without delayed track binding')
    p.add_argument('--strict-east', action='store_true',
                   help='disable conditional axis retries; restore the old hall first-position control')
    p.add_argument('--east-first', action='store_true',
                   help='sensitivity control: first position per eastern fragment; keep species and survival')
    p.add_argument('--town-only', action='store_true',
                   help='old comparison: start at west when no town title precedes east')
    p.add_argument('--index',type=Path,help='optional cached output of map_index on this video')
    p.add_argument('--fps',type=float,help='dense title scan instead of key pictures')
    p.add_argument('--seed',type=lambda s:int(s,0),help='required for AT on unknown recordings')
    p.add_argument('--save-support',action='store_true',help='export each cut mask for separate validation')
    p.add_argument('--east-display-clock',action='store_true',
                   help='test sustained three-picture intervals on a 60 Hz east recording')
    p.add_argument('--party-size',type=int,choices=range(1,5),default=1,
                   help='ordinary linked party on one console (experimental, default solo)')
    p.add_argument('--touch-origin',type=int,nargs=2,metavar=('X','Y'),default=(128,107),
                   help='centre of the blue input ring on the 256x192 lower screen')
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
    if not (0 <= args.touch_origin[0] < 256 and 0 <= args.touch_origin[1] < 192):
        p.error('touch origin outside the lower screen')
    if args.east_display_clock and ('F05' not in args.maps or args.town_only or args.mode=='probe'):
        p.error('--east-display-clock requires eastern motion without legacy timing probes')
    if args.party_size > 1 and args.mode == 'probe':
        p.error('legacy timing probes require solo motion')
    args.dag_edge = args.mode in ('hybrid', 'dag')
    args.requery = args.mode == 'hybrid' and 'F06' in args.maps and not args.no_requery
    if args.no_requery and args.mode != 'hybrid':
        p.error('--no-requery applies to the hybrid policy only')
    if args.edge_history and not args.dag_edge:
        p.error('--edge-history cannot be used with --legacy or --probe')
    args.maps = tuple(k for k in ROUTE if k in args.maps)
    if args.strict_east and args.east_first:
        p.error('--strict-east and --east-first are mutually exclusive')
    if args.east_first and ('F05' not in args.maps or args.town_only or args.mode != 'hybrid'):
        p.error('--east-first requires hybrid east inference')
    if args.hall_horizon is not None and (not args.hall_bank or args.hall_horizon <= 0 or args.hall_horizon % 3):
        p.error('--hall-horizon requires --hall-bank and a positive multiple of 3')
    if args.shrine_visit != 'auto' and not args.hall_bank:
        p.error('--shrine-visit requires --hall-bank')
    if args.hall_first_only and not args.hall_bank:
        p.error('--hall-first-only requires --hall-bank')
    if args.hall_bank and (args.maps != ROUTE or args.town_only):
        p.error('--hall-bank requires both fields and route identification')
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
    targets = ROUTE
    if args.hall_bank and args.shrine_visit == 'auto':
        targets += ('D04', 'D04M01', 'D04M02')
    scan = (json.loads(args.index.read_text()) if args.index else
            index(args.rom,args.video,targets,args.fps))
    if (scan['video']!=args.video.name or scan['bytes']!=args.video.stat().st_size or
            not set(ROUTE)<=set(scan['targets'])):
        raise SystemExit('wrong recording or missing route titles in index')
    result = dict(scan=scan, offline=True, certified=False, maps=args.maps, seed=seed,
                  diagnostic_probe=args.mode == 'probe', town_only=args.town_only, east_first=args.east_first,
                  strict_east=args.strict_east, party_size=args.party_size, touch_origin=args.touch_origin,
                  east_display_clock=args.east_display_clock, hall_horizon=args.hall_horizon,
                  hall_tracks=bool(args.hall_bank and not args.hall_first_only),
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
        zones = {name:20000+int(name[1:]) for name in args.maps}
        if args.hall_bank:
            from monster_match import load_matcher
            args.matcher = load_matcher(args.hall_bank)
            zones['D04M02'] = 7402
        maps = resources(args.rom,list(zones.values()))
        rules = load_behaviours(args.rom)
        for name, zone in zones.items():
            models[name] = Slide(tape,*maps[zone],rules,
                                 motion=Motion(survey.assets),budget=16384)
    for ordinal, window in enumerate(windows(scan['visits'])):
        row = dict(window=window)
        if args.hall_bank:
            row['shrine_visit'] = shrine_visit(args.shrine_visit, ordinal, scan['visits'], window[2])
        begin = monotonic()
        try:
            run_clip(args,row,survey,key,seed,models,atlas,review=review)
        except Unresolved as exc:
            row.update(status='UNRESOLVED',reason=str(exc))
        row['seconds'] = round(monotonic()-begin,3)
        result['passages'].append(row)
        print(window,row['status'],row.get('count',row.get('reason',row.get('failed'))),
              row['seconds'],flush=True)
        for label in ('main', 'axis_retry', 'first_position_control'):
            branch = row if label == 'main' else row.get(label)
            if not branch:
                continue
            if label != 'main':
                print(label, branch['status'], branch.get('count',branch.get('failed',branch.get('reason'))),
                      flush=True)
            if 'hall' in branch:
                hall = branch['hall']
                print(label, 'D04M02 control', hall['status'], hall.get('count',hall.get('reason','')),flush=True)
                for method, title in [('tracked', 'tracks 10 Hz'), ('dense', 'tracks 30 Hz'),
                                      ('label_probe', 'label probe (conditional)'), ('pulse', 'pulse (conditional)')]:
                    if method in hall:
                        tr = hall[method]
                        print(label, 'D04M02', title, tr['status'],
                              tr.get('count', tr.get('reason', tr.get('failed_at', ''))), flush=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
