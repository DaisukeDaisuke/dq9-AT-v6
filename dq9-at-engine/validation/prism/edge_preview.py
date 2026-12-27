"""Prefix-only F06 experiment: ask the DAG where a species would separate ATs.

No future markers, live detections or labelled nodes are needed at the
requested horizon. This conditional forecast must NOT replace the left cut.
"""
import argparse
import json
from pathlib import Path

import cv2 as cv

from field import Pose as FieldPose, Tick, Unresolved
from field_slide import Slide, Support
from map_load import MapLoads
from micro_slide import Observation
from player.movement import Motion
from player.node_domains import node_at
from player.pin_motion import Pose, advance
from reaction import load_behaviours
from run import resources
from shrine import Tape
from .auto_passage import decode, recording
from .dag_edge import Question
from .first_walk import Survey
from .micro import FREE
from .pin_passage import field_inputs, leg
from .seeded_passage import bits_of, update


def continuation(model, entry, box, path, cut, ahead):
    """Recover the actual retained input state; don't start from a marker."""
    def field_pose(p):
        xyz = (p.x,entry['raw'][1],p.z)
        return FieldPose(xyz,model.target_facing(p.yaw),node_at(model.nodes,xyz))

    p = Pose.entrance(entry)
    for command in path['commands']:
        p = advance(p,command,model.motion.table)
    if path['start']+len(path['commands'])-1 != cut or (p.x,p.z)!=tuple(path['poses'][-1]):
        raise Unresolved('disconnected_preview')
    before = field_pose(p)
    for f in range(cut+1,cut+ahead+1):
        p = advance(p,path['commands'][-1],model.motion.table)
        now = field_pose(p)
        if all(lo<=x<=hi for x,(lo,hi) in zip(now.xyz,box,strict=True)):
            raise Unresolved('preview_crosses_exit')
        yield Tick(f,now.xyz,now.facing,now.home,1,before=before)
        before = now


def preview(model, rows, segments):
    # Track 0 is reserved here for querying ANY actor; it is never bound.
    # Include exact centre lines on both sides. Marginals are not additive.
    species = tuple(sorted({sp for _,sp in model.species}))
    sides = {'-':(FREE[0],0), '+':(0,FREE[1])}
    questions = {f'X{x}Z{z}':Question(Observation(0,species,xx+zz))
                 for x,xx in sides.items() for z,zz in sides.items()}
    bits = 0
    for i,parents in rows.items():
        seq = segments[i]
        forecast = update(model,parents,seq,[()])
        memo = {}
        for state,node in forecast.items():
            bits |= node.bits
            for q in questions.values():
                q.inspect(model,state,node,seq[-1].xyz,memo)
            if len(memo)>model.budget:
                memo.clear()
    if not bits:
        raise Unresolved('empty_preview')
    return dict(at_count=bits.bit_count(),regions={k:q.report() for k,q in questions.items()})


def run(args):
    key,seed = recording(args.video,args.seed)
    if seed is None:
        raise Unresolved('missing_seed')
    survey = Survey(args.rom,args.enc,args.dev)
    # Trim before title, pose and colour extraction, not merely before matching.
    frames = decode(args.video,args.start,args.start+args.cut//30+1)[:args.cut+1]
    if len(frames)!=args.cut+1:
        raise Unresolved('short_clip')
    transitions,fields = survey.read(key,frames,read_player=False,selected=('F06',))
    if [k for k,_ in transitions][-2:]!=['F05','F06']:
        raise Unresolved('unconfirmed_west_entry')
    cues,spots = field_inputs(survey,frames,fields,args.cut)['F06']
    entry, = (e for e in survey.assets.entries['F06'] if e['source']=='F05')
    box = MapLoads(args.rom).walk_edges['F06>D04']['exit_box_q12']
    model = Slide(Tape(seed,args.lower+args.window+20000),*resources(args.rom,[20006])[20006],
                  load_behaviours(args.rom),motion=Motion(survey.assets),budget=16384)
    root = Support(((1<<args.window)-1)<<args.lower)
    rows,report,_ = leg(args,model,cues,spots,survey.assets,'F06',entry,root,box,dag_edge=True)
    if not rows:
        return dict(status='CONTRADICTION',through=report['cuts'][-1]['f'])
    segments = {i:list(continuation(model,entry,box,report['paths'][i],args.cut,args.ahead)) for i in rows}
    return dict(status='CONDITIONAL', through=args.cut, current_count=bits_of(rows).bit_count(),
                target=args.cut+args.ahead, assumption='hold_last_command',
                forecast=preview(model,rows,segments))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom','enc','dev','video','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--start',type=int,required=True,help='clip origin in MP4 seconds, before F05 -> F06')
    p.add_argument('--cut',type=int,required=True,help='last available 30 Hz sample, zero based')
    p.add_argument('--ahead',type=int,required=True,choices=range(1,31))
    p.add_argument('--seed',type=lambda s:int(s,0))
    p.add_argument('--lower',type=int,default=0)
    p.add_argument('--window',type=int,default=60000)
    p.add_argument('--width',type=int,default=8)
    p.set_defaults(beam=48,anchor=48)
    args = p.parse_args()
    if min(args.lower,args.cut,args.start)<0 or args.window<=0 or not 1<=args.width<=args.beam:
        p.error('invalid clip, AT range or trajectory count')
    cv.setNumThreads(1)
    try:
        result = run(args)
    except Unresolved as e:
        result = dict(status='UNRESOLVED',reason=str(e))
    result.update(video=args.video.name, start=args.start, certified=False,
                  window=[args.lower,args.lower+args.window-1],width=args.width)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(result['status'],result.get('current_count'),result.get('forecast',{}).get('at_count'))


if __name__=='__main__':
    main()
