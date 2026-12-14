"""Chapter 54. Offline evidence for the specific 60 Hz qJJclQfjXu8 MP4.

Manually identified transitions, not a production map/input detector. No AT,
RAM or fitted player positions. Compare free motion with independent markers.
"""
import argparse
from itertools import groupby
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from player.minimap_vision import arrow
from player.movement import Motion, State, TAU, q
from rom.rom_assets import Assets, fixed, lz, narc, nitro, script
from rta_node_input import register
from run import resources
from shrine import opportunity


START, END, FPS = 4690, 4761, 60
WINDOWS = {'F05': (4701,4717), 'F06': (4718,4739), 'D04': (4740,4743),
           'D04M01': (4744,4756), 'D04M02': (4756,4761)}
SAMPLES = (4693.8,4694.4,4700,4701.2,4701.4,4704.133,4711.333,4716,
           4718.25,4718.5,4722,4725.267,4729,4730.5,4733.2,4735,4738,4741,
           4742,4744.5,4751,4754,4757,4758)


def route(rom, assets):
    """Read all five transfers, including the type-2 D04 door, not just exits."""
    data = rom.read_bytes()
    fs = nitro(data)
    def get(name):
        return data[slice(*fs['data/map/'+name])]
    row, = [v for op,v in script(get('looladata.bin'))
            if op == 103 and v[2] == 'ベクセリア' and v[4] == 20005]
    result = {'F05': ('looladata:103',row[6:9],row[5])}
    for src,dst in zip(('F05','F06','D04','D04M01'), ('F06','D04','D04M01','D04M02')):
        choices = []
        for name,blob in narc(get(src+'.ambl')):
            if not name.endswith('.bmbl'):
                continue
            feature = None
            for op,v in script(lz(blob) if blob[0] == 16 else blob):
                if op == 115:
                    feature = v[0]
                if op == 114 and v[8] == dst:
                    choices.append((name+':114',v[11:14],v[14]))
                if (op == 116 and feature == 2 and len(v) >= 11 and v[2]&8 and v[4] == dst):
                    choices.append((name+':116',v[7:10],v[10]))
        result[dst], = choices
    entries = {}
    for key,(source,xyz,yaw) in result.items():
        cfg = assets.configs[key]
        raw = list(map(fixed,xyz))
        mini = [o+q(raw[j],cfg['scale']) for o,j in zip(cfg['origin'],(0,2))]
        entries[key] = dict(source=source,xyz=raw,yaw_signed=fixed(yaw),map_pixel=mini)
    return entries


def direction(bottom):
    """Diagnostic blue ray from the outdoor ring. Not proof of an input mode."""
    b,g,r = cv2.split(bottom.astype(np.int16))
    y,x = np.where((b>192) & (b-r>120) & (g-r>52) & (b-g>27))
    x,y = x-127,y-101
    d = x*x+y*y
    if len(x)<=50 or d.min()>=100 or d.max()<225:
        return None
    v = np.column_stack((x[d>100],y[d>100]))
    axis = np.linalg.eigh(v.T@v)[1][:,-1]
    axis *= np.sign(v.mean(axis=0)@axis)
    return round(np.arctan2(*axis)*4096) % TAU


def capture(video):
    cmd = ['ffmpeg','-v','error','-ss',str(START),'-i',str(video),'-t',str(END-START),
           '-vf','crop=1920:720:0:0,scale=512:192:flags=area','-pix_fmt','bgr24','-f','rawvideo','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as p:
        for i in range((END-START)*FPS):
            buf = p.stdout.read(512*192*3)
            if len(buf) != 512*192*3:
                raise ValueError('short MP4 segment')
            yield i,np.frombuffer(buf,np.uint8).reshape(192,512,3)
        if p.stdout.read() or p.wait():
            raise ValueError('expected 60 fps chapter 46 video')


def select(s, height, nodes, motion):
    # Counterfactual only: all nodes free, 0x1200 home rule, fixed height.
    si,co = map(int,motion.table[(s.yaw<<12)//TAU])
    ids,random = opportunity(nodes,(s.x,height,s.z),(si,0,co),1).select(set())
    return ('mod' if random else 'front', [nodes[n]['id'] for n in ids])


def check(rom,video,sheet):
    assets = Assets(rom)
    motion = Motion(assets)
    entries = route(rom,assets)
    maps = resources(rom,[20005,20006])
    sample_ids = {round((t-START)*FPS) for t in SAMPLES}
    images = []
    arrows = {k:[] for k in WINDOWS}
    legacy = {k:0 for k in WINDOWS}
    result = dict(entries=entries,windows={},samples=[],conditional=True)
    for i,im in capture(video):
        t = START+i/FPS
        if sheet and i in sample_ids:
            pic = im.copy()
            cv2.putText(pic,f'{t:.3f}',(2,188),0,.48,(255,255,255),1)
            images.append(pic)
        key = next((k for k,(a,b) in WINDOWS.items() if a<=t<b),None)
        if not key:
            continue
        target = direction(im[:,256:])
        if not i%4:
            legacy[key] += int(arrow(im[:,256:,::-1],assets.arrow_palette) is not None)
        if target is None:
            continue  # no assumption of stopping
        arrows[key].append(i)
        if key not in ('F05','F06'):
            continue
        if len(arrows[key])==1:
            cfg = assets.configs[key]
            ref = assets.images[cfg['image']][:,:,::-1].copy()
            ref[ref[:,:,1]==0] = (75,154,202)
            x,height,z = entries[key]['xyz']
            states = [State(x,z,entries[key]['yaw_signed']%TAU,0)]*2
            nodes = maps[20000+int(key[1:])][0]
            stats = result['windows'][key] = dict(single_blob=0,inside=[0,0],selector_change=0)
        elif i!=arrows[key][-2]+1:
            raise ValueError('broken arrow run: do not integrate across a missing cue')
        j = (i-arrows[key][0])%2
        states[j] = motion.step(states[j],target,2)
        if i%4 and i not in sample_ids:
            continue
        reg = register(im[:,:256],ref)
        if not reg or len(reg['markers'])!=1:
            continue
        mx,mz,_ = reg['markers'][0]
        marker = (mx-reg['shift'][0],mz-reg['shift'][1])
        pixels = [[o+q(v,cfg['scale']) for o,v in zip(cfg['origin'],(s.x,s.z))] for s in states]
        choices = [select(s,height,nodes,motion) for s in states]
        if not i%4:
            stats['single_blob'] += 1
            for phase,pixel in enumerate(pixels):
                stats['inside'][phase] += int(max(abs(a-b) for a,b in zip(pixel,marker))<=1.5)
            stats['selector_change'] += int(choices[0]!=choices[1])
        if i in sample_ids or (choices[0]!=choices[1] and not i%4 and stats['selector_change']==1):
            result['samples'].append(dict(t=round(t,3),marker=[round(v,2) for v in marker],
                                          predicted=pixels,empty_selector=choices))
    for k,indices in arrows.items():
        runs = []
        for _,group in groupby(enumerate(indices),lambda x:x[1]-x[0]):
            rows = [i for _,i in group]
            runs.append([round(START+rows[0]/FPS,3),round(START+rows[-1]/FPS,3),len(rows)])
        result['windows'].setdefault(k,{}).update(blue_runs=runs,legacy_15Hz=legacy[k])
    if sheet and not cv2.imwrite(str(sheet),np.vstack([np.hstack(images[i:i+2]) for i in range(0,len(images),2)])):
        raise ValueError('cannot write contact sheet')
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rom',type=Path)
    parser.add_argument('video',type=Path)
    parser.add_argument('--sheet',type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.rom,args.video,args.sheet),ensure_ascii=False))
