"""One local timing alternative, only after a whole observation fails.

The saved cut contains no future inputs. Re-run the player, the shared
pickup sweep and the generation/slot clocks on ONE changed update. No AT
adjustment, no independent delay per actor or Cartesian product of lags.
"""
from collections import defaultdict
from copy import copy
from dataclasses import dataclass, replace

from field import Unresolved
from player.approach import Path


@dataclass(frozen=True)
class Delayed(Path):
    lag: tuple = ()  # (zone update, extra video sample); phase is post-change


def snapshot(lane):
    walk = copy(lane.walk)
    walk.pending = []
    return replace(lane,walk=walk,sweep=replace(lane.sweep))


class Retry:
    def __init__(self, cfg):
        self.window = cfg.get('window',2)
        self.budget = cfg.get('budget',32768)
        if type(self.window) is not int or self.window<0 or type(self.budget) is not int or self.budget<1:
            raise ValueError('lag_retry window or budget')
        self.reports = []

    def save(self, lanes, sample):
        self.start = sample
        self.cues = []
        self.markers = defaultdict(list)
        self.left = [snapshot(l) for l in lanes if not isinstance(l.walk.path,Delayed)] if self.window else []

    def alternatives(self, approach):
        # One defect per field, in the last `window` updates since the cut.
        # Sample alignment is a separate hypothesis from the hardware tick.
        self.trials = self.work = 0
        for lane in self.left:
            w = lane.walk
            p = w.path
            n = (len(self.cues)+int(self.start%2==p.phase))//2
            for index in range(w.index+n-1,max(w.index-1,w.index+n-self.window-1),-1):
                cfg = w.profile
                change = cfg.get('changes',{}).get(str(index),{})
                dt = change.get('true_ms',cfg['true_ms'])
                if (dt not in (33,34) or change.get('ticks',cfg['ticks'])!=2 or
                        change.get('effective_ms',cfg.get('effective_ms',dt))!=dt):
                    continue
                for slip in (0,1):
                    self.trials += 1
                    self.work += max(1,n)*(1+len(lane.rows))
                    if self.work>self.budget:
                        raise Unresolved('lag_budget')
                    alt = snapshot(lane)
                    walk = alt.walk
                    patch = dict(change,true_ms=50,effective_ms=50,ticks=3)
                    walk.profile = dict(cfg,changes={**cfg.get('changes',{}),str(index):patch})
                    walk.path = Delayed(p.phase^slip,p.home_rule,p.start_ms,p.profile,
                                        p.yaw_offset,p.cue_offset,(index,slip))
                    first = self.start+int(self.start%2!=p.phase)
                    for sample,(pts,target) in enumerate(self.cues,self.start):
                        due = first+2*(walk.index-w.index)+slip*(walk.index>=index)
                        if sample==due:
                            walk.step(pts,target,lambda ms:approach.scan(alt.sweep,ms))
                        if any(not walk.inside(box,approach.cfg['marker_margin'])
                               for box in self.markers.get(sample+1,())):
                            break
                    else:
                        if walk.index>index:
                            yield alt
