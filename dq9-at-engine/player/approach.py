"""Chapter 54 transfer and blue-ring hypotheses, shared by live and validation."""
from dataclasses import dataclass

import cv2
import numpy as np

from field import Pose, Tick, Unresolved, holds
from player.movement import State, TAU, q
from rom.rom_assets import fixed, lz, narc, nitro, script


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


@dataclass(frozen=True)
class Path:
    phase: int
    home_rule: str
    start_ms: int
    profile: int
    yaw_offset: int = 0       # shared camera calibration
    cue_offset: int = 0       # residual for one continuous arrow observation


@dataclass(frozen=True)
class Crossing:
    pts: float
    update: int
    xyz: tuple


class Walk:
    """A finite Q12 path, persisted across all observation cuts of this zone."""
    def __init__(self, motion, entry, nodes, path, profile, tod, *, exit_box=None):
        x,self.height,z = entry['xyz']
        self.motion = motion
        self.state = State(x,z,entry['yaw_signed']%TAU,0)
        self.nodes,self.path,self.profile,self.tod = nodes,path,profile,tod
        self.home = holds(nodes,entry['xyz'],None,path.home_rule)
        self.index = self.elapsed = 0
        self.pending = []
        self.exit_box = exit_box
        self.crossing = None
        self.fade_ms = 0
        self.target = self.state.yaw

    @property
    def xyz(self):
        return self.state.x,self.height,self.state.z

    def step(self, pts, goal, scan, shared=None):
        # Changes are indexed by physical update, not by observation number.
        cfg = self.profile
        change = cfg.get('changes',{}).get(str(self.index),{})
        dt = change.get('true_ms',cfg['true_ms'])
        effective = change.get('effective_ms',cfg.get('effective_ms',dt))
        ticks = change.get('ticks',cfg['ticks'])
        target = (goal+self.path.yaw_offset+self.path.cue_offset)%TAU
        # One video sample in one map. Timers and RNG do not affect free
        # movement; the old pose, held node and this actual tick count do.
        old = self.state
        before = None
        loading = self.crossing is not None
        run = True
        if self.exit_box is not None:
            # Normal solo ordering: generation, latched movement, new input,
            # enemies, exit test. Stage 0 requests standstill on the NEXT tick.
            si,co = map(int,self.motion.table[(old.yaw<<12)//TAU])
            before = Pose(self.xyz,(si,0,co),self.home)
            command,target = target,self.target
            run = self.index>0 and not loading
            if loading:
                if type(effective) is not int or not 0<=effective<=50:
                    raise Unresolved('source_fade_unresolved')
                self.fade_ms += effective
            else:
                self.target = command
        key = (old.x,old.z,old.yaw,old.speed,self.height,self.home,self.path.home_rule,target,ticks,run)
        if shared is not None and key in shared:
            self.state,self.home,si,co = shared[key]
        else:
            if run:
                self.state = self.motion.step(old,target,ticks)
            else:
                self.state = self.motion.step(old,target,ticks,run=False)
            self.home = holds(self.nodes,self.xyz,self.home,self.path.home_rule)
            si,co = map(int,self.motion.table[(self.state.yaw<<12)//TAU])
            if shared is not None:
                shared[key] = self.state,self.home,si,co
        xyz = self.xyz
        enabled = self.elapsed >= -self.path.start_ms
        self.pending.append(Tick(pts,xyz,(si,0,co),self.home,change.get('tod',self.tod),
                                 dt,effective,ticks,scan(effective) if not loading and change.get('scan',True) else (0,),
                                 generate=not loading and change.get('generate',enabled),move=change.get('move',True),
                                 register=change.get('register',True),before=before))
        self.index += 1
        self.elapsed += dt
        if self.exit_box is not None and not loading and all(
                lo<=x<=hi for x,(lo,hi) in zip(xyz,self.exit_box,strict=True)):
            self.crossing = Crossing(pts,self.index,xyz)

    def inside(self, marker, margin):
        return all(lo-margin<=p<=hi+margin for (lo,hi),p in zip(marker,(self.state.x,self.state.z)))
