"""Re-evaluate a saved persistent_slide graph without destroying its history.

Only model fits are reported. Unimplemented transitions and an incomplete
graph must never become an AT exclusion. The archive is seed independent.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sqlite3


def ints(s):
    return tuple(int(x) for x in s.split(',') if x)


class Graph:
    def __init__(self, path):
        self.path = Path(path)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.nodes = {}
        self.rows = {}
        self.layers = defaultdict(list)
        self.actors = defaultdict(list)
        self.edges = defaultdict(list)
        self.guards = {}
        self.classes = {}
        self.shapes = {}
        self.schedule = {}
        self.draws = defaultdict(list)
        with self.path.open(encoding='utf-8') as f:
            for line in f:
                tag, *v = line.rstrip('\n').split('\t')
                if tag == 'META':
                    version, complete, requested, built, active, phase, self.reason = v
                    if version != '1':
                        raise ValueError('archive version')
                    self.complete = bool(int(complete))
                    self.requested, self.built = int(requested), int(built)
                    self.active, self.phase = int(active), int(phase)
                elif tag == 'CLASS':
                    self.classes[int(v[0])] = ints(v[1])
                elif tag == 'SHAPE':
                    self.shapes[int(v[0])] = (int(v[1]),bool(int(v[2])),ints(v[3]))
                elif tag == 'SCHEDULE':
                    self.schedule[int(v[0])] = tuple(map(int,v[1:]))
                elif tag == 'GUARD':
                    self.guards[int(v[0])] = tuple(map(int, v[1:]))
                elif tag == 'ROW':
                    self.rows[int(v[0])] = (int(v[1]), tuple(map(float, v[2:])))
                elif tag == 'NODE':
                    n = tuple(map(int, v[:2]))
                    self.nodes[n] = tuple(map(int, v[2:]))
                    self.layers[n[0]].append(n)
                elif tag == 'ACTOR':
                    n = tuple(map(int, v[:2]))
                    self.actors[n].append((int(v[2]), int(v[3]),
                                           tuple(map(float, v[4:7]))))
                elif tag == 'EDGE':
                    i, j, k, parent, dy = map(int, v[:5])
                    self.edges[i].append(((i-1, parent), (i, j), k, dy, ints(v[5])))
                elif tag == 'DRAW':
                    self.draws[tuple(map(int, v[:3]))].append(v[3:])
                else:
                    raise ValueError('archive record '+tag)
        if self.layers[0] != [(0, 0)] or self.built not in range(self.requested+1):
            raise ValueError('invalid root/horizon')


def evidence(text):
    frames = defaultdict(lambda: defaultdict(list))
    counts = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        name, frame, value, *args = line.split()
        frame, value = int(frame), int(value)
        if name == '@complete':
            if args or frame in counts or value < 0:
                raise ValueError('invalid complete count')
            counts[frame] = value
            continue
        if not name.startswith(('R_', 'G_')) or value <= 0:
            raise ValueError('invalid track')
        kind = args.pop(0) if args else 'species'
        if args and args[-1].startswith('w='):
            w = float(args.pop()[2:])
        else:
            w = 1.
        data = tuple(map(float, args))
        if kind not in ('species', 'world_xz', 'distance3d') or len(data) != {'species':0,'world_xz':3,'distance3d':2}[kind]:
            raise ValueError('invalid observation')
        if not all(map(math.isfinite, (*data,w))) or w < 0 or (data and data[-1] < 0):
            raise ValueError('invalid observation value')
        frames[frame][name].append((value,kind,data,w))
    return frames, counts


def supports(o, actor, p):
    species, kind, data, _ = o
    _, sp, pos = actor
    if species != sp:
        return False
    if kind == 'species':
        return True
    if kind == 'world_xz':
        x,z,eps = data
        return math.hypot(pos[0]-x,pos[2]-z) <= eps
    d,eps = data
    return abs(math.dist(pos,p)-d) <= eps


def bindings(samples, actors, p, prior):
    """Natural join on stable individual IDs, not on Z alone."""
    tracks = [(k,v) for k,v in samples.items() if k.startswith('R_')]
    assigned = dict(prior)
    def rec(i):
        if i == len(tracks):
            yield tuple(sorted(assigned.items()))
            return
        name, obs = tracks[i]
        old = assigned.get(name)
        for actor in actors:
            ident = actor[0]
            if old is not None and ident != old:
                continue
            if old is None and ident in assigned.values():
                continue
            if any(supports(o,actor,p) for o in obs):
                assigned[name] = ident
                yield from rec(i+1)
                if old is None:
                    del assigned[name]
    yield from rec(0)


def soft_score(samples,actors,p):
    """Same conditional max-weight partial injection as the concrete engine."""
    best={0:0.}
    for name,obs in samples.items():
        if not name.startswith('G_'):
            continue
        new=best.copy()
        for mask,score in best.items():
            for i,actor in enumerate(actors):
                if mask>>i&1:
                    continue
                w=max((o[3] for o in obs if supports(o,actor,p)),default=-1.)
                if w>=0:
                    m=mask|(1<<i)
                    new[m]=max(new.get(m,0.),score+w)
        best=new
    return max(best.values())


def solve(g, text, seed, lo, hi, *, context_budget=1000000, end=None):
    if not 0 <= lo <= hi or not 0 <= seed < 2**32 or context_budget < 1:
        raise ValueError('bad seed/range/budget')
    frames, counts = evidence(text)
    known = {f for f,_ in g.rows.values()}
    outside = sorted((set(frames)|set(counts))-known)
    if end is None:
        end = g.built
    if not 0 <= end <= g.built:
        raise ValueError('end outside stored graph')
    outside = sorted(set(outside)|{f for i,(f,_) in g.rows.items() if i>end and (f in frames or f in counts)})
    n = hi-lo+1
    universe = (1 << n)-1
    # Affine jump, so a high absolute starting index need not be iterated.
    x,m,b,k = seed,0x41c64e6d,0x3039,lo
    while k:
        if k&1:
            x = (m*x+b)&0xffffffff
        b,m = ((m+1)*b)&0xffffffff,(m*m)&0xffffffff
        k >>= 1
    raw = []
    for _ in range(n+max((v[0] for v in g.guards.values()),default=0)):
        raw.append((x>>16)&32767)
        x = (x*0x41c64e6d+0x3039)&0xffffffff
    @lru_cache(None)
    def mask(guard):
        y,s,c = g.guards[guard]
        klass = g.classes[s]
        return sum(1<<i for i in range(n) if klass[raw[i+y]]==c)
    def edge_mask(guards):
        result = universe
        for guard in guards:
            result &= mask(guard)
        return result
    root = ((0,0),())
    reach = {root:universe}
    links = []
    reasons = []
    forward = {root:universe}
    unresolved = 0
    # Unfiltered model reach also tracks branches lost at an earlier observation.
    # Their unsupported continuations are not proof of exclusion.
    unfiltered = {(0,0):universe}
    visited = 1
    scores = [0.]*n
    stopped = False
    done = 0
    for i in range(1,end+1):
        new_unfiltered = defaultdict(int)
        new = defaultdict(int)
        by_node = defaultdict(list)
        for ctx,m in reach.items():
            by_node[ctx[0]].append((ctx,m))
        f,p = g.rows[i]
        for src,dst,k,dy,guards in g.edges[i]:
            em = edge_mask(guards)
            new_unfiltered[dst] |= unfiltered.get(src,0)&em
            if g.nodes[dst][1]:
                unresolved |= new_unfiltered[dst]
            actors = g.actors[dst]
            for ctx,m in by_node[src]:
                before=m
                m &= em
                eid=(i,dst[1],k)
                if before&~m:
                    reasons.append((ctx,eid,'random_guard',hex(before&~m)))
                if not m:
                    continue
                if f in counts and len(actors)!=counts[f]:
                    reasons.append((ctx,eid,'complete_count_mismatch',hex(m)))
                    continue
                found=False
                for assignment in bindings(frames.get(f,{}),actors,p,ctx[1]):
                    found=True
                    nxt = (dst,assignment)
                    new[nxt] |= m
                    links.append((ctx,nxt,eid,m))
                    if len(links)+visited+len(new)+len(reasons)>context_budget:
                        stopped = True
                        break
                if not found:
                    reasons.append((ctx,eid,'track_assignment_mismatch',hex(m)))
                if stopped: break
                if len(links)+visited+len(new)+len(reasons)>context_budget:
                    stopped=True
                    break
            if stopped: break
            if len(links)+visited+len(new)+len(reasons)>context_budget:
                stopped=True
                break
        if stopped:
            break
        if any(k.startswith('G_') for k in frames.get(f,{})):
            for node,m in new_unfiltered.items():
                if not m:
                    continue
                w=soft_score(frames[f],g.actors[node],p)
                if w:
                    while m:
                        bit=m&-m
                        scores[bit.bit_length()-1]+=w
                        m-=bit
        reach,unfiltered = dict(new),dict(new_unfiltered)
        forward.update(reach)
        visited += len(reach)
        done=i
    # Backward support includes the full binding context; no cross-world joins.
    backward = dict(reach) if not stopped else {}
    active = defaultdict(int)
    active_contexts = []
    for src,dst,edge,m in reversed(links):
        live = m & backward.get(dst,0)
        if m&~live:
            reasons.append((src,edge,'no_supported_suffix' if not stopped else 'unresolved_limit',hex(m&~live)))
        if live:
            backward[src] = backward.get(src,0)|live
            active[edge] |= live
            active_contexts.append((src,dst,edge,hex(live)))
    def zs(m):
        return [lo+i for i in range(n) if m>>i&1]
    terminal = []
    if not stopped:
        for (node,assignment),m in reach.items():
            y,unsupported,*_ = g.nodes[node]
            terminal.append(dict(node=node,bindings=assignment,Y=y,unsupported=bool(unsupported),Z=zs(m)))
    candidates = sorted({(z,t['Y'],z+t['Y']) for t in terminal for z in t['Z']})
    incomplete = stopped or done!=end or not g.complete or bool(outside)
    if incomplete:
        unresolved = universe
    return dict(certified=False,archive_sha256=g.sha256,seed=seed,lo=lo,hi=hi,
                status='UNRESOLVED_LIMIT' if stopped or not g.complete else
                       'UNRESOLVED_OUTSIDE_GRAPH' if outside else 'MODEL_ONLY',
                incomplete=incomplete, built=g.built, evaluated=done,
                outside_observations=outside, unresolved_Z=zs(unresolved),
                candidates=candidates,terminal=terminal,
                active_edges=[(e,hex(m)) for e,m in sorted(active.items())],
                active_contexts=active_contexts,
                forward=[(c,hex(m)) for c,m in forward.items()],
                backward=[(c,hex(m)) for c,m in backward.items()],
                reasons=reasons,
                contexts=visited, soft_groups=sum(k.startswith('G_') for s in frames.values() for k in s),
                scores=[(z,scores[z-lo]) for z in sorted({v[0] for v in candidates})],
                soft_score_implemented=True)


def save_revision(db_path, g, text, result):
    """Append-only evidence revisions, atomically stored with the active view."""
    with sqlite3.connect(db_path) as db:
        db.execute('CREATE TABLE IF NOT EXISTS revisions (id INTEGER PRIMARY KEY, archive TEXT NOT NULL, evidence TEXT NOT NULL, result TEXT NOT NULL)')
        return db.execute('INSERT INTO revisions(archive,evidence,result) VALUES(?,?,?)',
                          (g.sha256,text,json.dumps(result,separators=(',',':')))).lastrowid


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('tracks',type=Path)
    p.add_argument('db',type=Path)
    p.add_argument('--seed',type=lambda x:int(x,0),required=True)
    p.add_argument('--lo',type=int,required=True)
    p.add_argument('--hi',type=int,required=True)
    p.add_argument('--end',type=int)
    p.add_argument('--context-budget',type=int,default=1000000)
    a=p.parse_args()
    g=Graph(a.archive); text=a.tracks.read_text(encoding='utf-8')
    r=solve(g,text,a.seed,a.lo,a.hi,end=a.end,context_budget=a.context_budget)
    revision=save_revision(a.db,g,text,r)
    print(json.dumps(dict(revision=revision,status=r['status'],joint=len(r['candidates']),
                          current_AT=len({x[2] for x in r['candidates']}),
                          active_edges=len(r['active_edges']),contexts=r['contexts'],
                          unresolved_Z=len(r['unresolved_Z']),certified=False)))
    return 3 if r['incomplete'] else 0


if __name__=='__main__':
    raise SystemExit(main())