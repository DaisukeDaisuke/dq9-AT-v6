"""Explain the first failed observation. Never publish these relaxed masks as ATs."""
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache

from field import Unresolved, sub
from field_slide import read_offsets
from micro_slide import interpretations
from relative_field import Cut, Relative, clock_cells, empty
from run import union
from .micro import FREE, observations
from .seeded_passage import bits_of, update


def wildcard(model, lanes, spots, failed, margin):
    """Necessary condition without an AT window, from this field's empty entry.

    Every new RNG read is free, but a repeated species read must be consistent.
    Erase only the past edges after each cut: future reads of live actors still
    carry their domains. This is an existence test, NOT an alternative AT list.
    """
    rel = Relative(model.nodes,model.groups,model.rules,high=model.high,
                   motion=model.motion,budget=model.budget)
    names = {}
    demand = {}
    for f in sorted(spots):
        if f > failed:
            break
        obs = observations(dict(f=f,spots=spots[f]),names,margin,'all')
        demand[f] = interpretations([obs],f,model.budget)
    peak = 0
    before = []
    survivors = {}
    unfinished = []
    for lane,seq in lanes.items():
        cuts = clock_cells(model.groups,[t.true_ms for t in seq.values() if t.pts <= failed and t.generate])
        rows = {k:v for c,_ in cuts for k,v in empty(c).items()}
        previous = -1
        try:
            for f,options in demand.items():
                ticks = [t for k,t in seq.items() if previous < k <= f]
                if f == failed:
                    before.append(lane)
                end = {}
                for option in options:
                    for key in rel.join(rows,ticks,ticks[-1].xyz,option):
                        state,_ = key
                        end[key] = Cut(f,state,state.y,{})
                        if len(end)>model.budget:
                            raise Unresolved('relative_budget')
                rows = end
                peak = max(peak,len(rows))
                if not rows:
                    break
                previous = f
            if rows:
                survivors[lane] = sorted({s.y for s,_ in rows})
        except Unresolved as e:
            unfinished.append((lane,str(e)))
    return dict(before=before,possible_y=survivors,unfinished=unfinished,peak=peak)


def edge_control(model, lanes, parents, previous, spots, tracks, margin):
    """A post-hoc control on the remaining observations, not accepted support."""
    tracks = dict(tracks)
    rows = parents
    end = max(map(max,lanes.values()))
    cuts = []
    for f in sorted({k for k in spots if k > previous} | {end}):
        obs = []
        for s in spots.get(f,()):
            # A 19x19 voting patch close to the image edge can be clipped.
            near = min(s['x'],255-s['x'],s['y'],191-s['y']) < 19
            obs.extend(observations(dict(f=f,spots=[s]),tracks,margin+9*near,'all'))
        options = interpretations([obs],f,model.budget)
        following = {}
        for i,states in rows.items():
            ticks = [t for k,t in lanes[i].items() if previous < k <= f]
            if not ticks:
                raise Unresolved('empty_segment')
            children = update(model,states,ticks,options)
            if children:
                following[i] = children
        rows = following
        cuts.append((f,bits_of(rows).bit_count()))
        if not rows:
            break
        previous = f
    return dict(first=cuts[0],last=cuts[-1],end=end)


def widths(node, registrations=None):
    """AT masks by cost of this last observation interval ONLY."""
    pending = [(node,0,node.bits)]
    result = defaultdict(int)
    seen = defaultdict(int)
    while pending:
        n,d,bits = pending.pop()
        bits &= ~seen[n,d]
        if not bits:
            continue
        seen[n,d] |= bits
        if n.boundary is not None:
            result[d] |= bits << d
        else:
            for e in n.edges:
                supported = bits & e.mask
                if not supported:
                    continue
                if registrations is not None and e.birth is not None:
                    b = e.birth
                    registrations[b.born,b.birth,b.group,b.b] |= supported << d
                pending.append((e.parent,d+e.width,supported>>e.width))
    return result


def counts(masks):
    return {k:v.bit_count() for k,v in sorted(masks.items())}


def explain(model, lanes, previous, failed, parents, options, spots, tracks, margin):
    """Lift only the last spatial constraint, keeping correspondence and species.

    The resulting states still carry the previous camera domain. Test every
    spatial component on the SAME actor assignment and the SAME end bits.
    """
    @lru_cache(None)
    def frame(pixels):
        row = dict(f=failed,spots=spots[failed])
        return tuple(o.choices(failed)[0] for o in observations(row,dict(tracks),pixels,'all'))

    def variant(s, x=True, z=True, span=True):
        return replace(s,relative=(s.relative[:2] if x else FREE[:2]) +
                       (s.relative[2:] if z else FREE[2:]),span=s.span if span else ())

    tests = {'omit_x':dict(x=False), 'omit_z':dict(z=False), 'omit_span':dict(span=False),
             'omit_horizontal':dict(x=False,span=False), 'omit_box':dict(x=False,z=False)}
    masks = dict.fromkeys([*tests,'omit_position','new_links'],0)
    widths_all,ages = defaultdict(int),defaultdict(int)
    registrations = defaultdict(int)
    single = defaultdict(int)
    memo = {}
    nearest = None
    actors = defaultdict(set)
    loose = [tuple(replace(s,relative=FREE,span=()) for s in option) for option in options]
    detached = [tuple(replace(s,track=10**9+s.track) for s in option) for option in options]
    for lane,rows in parents.items():
        seq = [t for f,t in lanes[lane].items() if previous < f <= failed]
        pos = seq[-1].xyz
        masks['new_links'] |= union(n.bits for n in update(model,rows,seq,detached).values())
        for state,n in update(model,rows,seq,loose).items():
            masks['omit_position'] |= n.bits
            for width,mask in widths(n,registrations).items():
                widths_all[width] |= mask
            for name,change in tests.items():
                if model.finish(state,pos,[variant(s,**change) for s in frame(margin)]) is not None:
                    masks[name] |= n.bits
            assigned = [next(a for a in state.actors if s.track in a.tracks) for s in frame(margin)]
            for a,s in zip(assigned,frame(margin),strict=True):
                if model.finish(state,pos,[s]) is not None:
                    single[s.track] |= n.bits
                x,_,z = sub(a.pos,pos)
                actors[s.track].add((a.born,model.nodes[a.birth]['id'],a.state,x,z))
            # A-B, including earlier draws since sighting a still-live actor.
            for offsets,mask in read_offsets(n,tuple(a.born for a in assigned),memo=memo).items():
                ages[offsets] |= mask
            lo,hi = margin,512 if nearest is None else nearest['margin']-1
            if hi <= margin or model.finish(state,pos,frame(hi)) is None:
                continue
            while hi-lo > 1:
                mid = (hi+lo)//2
                if model.finish(state,pos,frame(mid)) is None:
                    lo = mid
                else:
                    hi = mid
            nearest = dict(margin=hi,lane=lane,xyz=pos,actors=[dict(born=a.born,
                           node=model.nodes[a.birth]['id'],state=a.state,delta=sub(a.pos,pos),
                           species=a.seen) for a in assigned],widths=counts(widths(n)))
    details = []
    for s,spot in zip(frame(margin),spots[failed],strict=True):
        values = actors[s.track]
        detail = dict(track=s.track,segment=spot['segment'],spot=[spot['x'],spot['y']],
                      species=spot['bound'],relative=s.relative,span=s.span,
                      only_this_position=single[s.track].bit_count())
        if values:
            detail.update(births=sorted({v[:3] for v in values}),
                          range_q12=[(min(x),max(x)) for x in list(zip(*values))[3:]])
        details.append(detail)
    if masks['omit_position'] != union(widths_all.values()) or masks['omit_position'] != union(ages.values()):
        raise AssertionError('missing common history')
    diagnostics = dict(counts=counts(masks),widths=counts(widths_all),
                       ages=[(k,m.bit_count()) for k,m in sorted(ages.items())],
                       nearest=nearest,observations=details)
    diagnostics['registrations'] = [dict(f=f,node=model.nodes[i]['id'],group=g,
                                         cost=d,count=m.bit_count())
                                    for (f,i,g,d),m in sorted(registrations.items())]
    diagnostics['wildcard'] = wildcard(model,lanes,spots,failed,margin)
    check = diagnostics['wildcard']
    if not set(parents) <= set(check['before']) | {i for i,_ in check['unfinished']}:
        raise AssertionError('free-draw control lost a seeded prefix')
    try:
        diagnostics['edge_control'] = edge_control(model,lanes,parents,previous,spots,tracks,margin)
    except Unresolved as e:
        diagnostics['edge_control'] = dict(unresolved=str(e))
    return diagnostics
