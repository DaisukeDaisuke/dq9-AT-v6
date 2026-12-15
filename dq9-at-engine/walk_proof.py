"""Conditional JPN walk handoff. A load is not an observation-to-entry gap."""
from collections import defaultdict

from consumers import entry_draws
from field import Unresolved
from field_slide import cut_widths
from pickup_timer import MAX_STEP_MS
from run import union
from shrine import numbers


# Normal 15-frame fade; stage 1 checks brightness BEFORE this tick's fade.
# Last partial tick can overshoot by at most 49 ms. One further old-field
# tick switches to stage 2, which unloads before actors unless it must wait.
FADE_MS = int(15*16.667)
OLD_MS_BEFORE_QUEUE_WAIT = FADE_MS-1+2*MAX_STEP_MS


def values(bits):
    return list(numbers(bits)) if bits.bit_count()<=32 else None


class WalkProof:
    """One active field, first automatic contact, load task next at queue head.

    The last visible source tick can be later than contact. Only the remaining
    old-actor time is bounded here. Other draws must be supplied independently
    of all surviving paths; missing evidence never means zero.
    """
    def __init__(self, atlas, spec):
        self.atlas = atlas
        if set(spec)!={'F05>F06','F06>first_shrine'}:
            raise ValueError('unexpected walk proof leg')
        self.spec = {'F05':spec['F05>F06'], 'F06':spec['F06>first_shrine']}
        self.edges = {'F05':atlas.walk_edges['F05>F06'], 'F06':atlas.walk_edges['F06>D04']}
        for name,leg in self.spec.items():
            allowed = {'stage2_wait_ms','other_draws'}
            if name=='F05':
                allowed.add('uncollected')
            if set(leg)-allowed or type(leg.get('uncollected',False)) is not bool:
                raise ValueError('invalid walk proof conditions')
            wait = leg.get('stage2_wait_ms')
            if wait is not None and (type(wait) is not int or wait<0):
                raise ValueError('invalid extra stage 2 wait')
            if 'other_draws' in leg:
                if not isinstance(leg['other_draws'],list):
                    raise ValueError('expected independent non-load draws')
                entry_draws(leg['other_draws'])
        self.loads = {'F05':atlas.load('F06',uncollected=self.spec['F05'].get('uncollected',False)).draws,
                      'F06':atlas.first_shrine['load_draws']}

    def inspect(self, name, paths):
        edge = self.edges[name]
        gate = self.atlas.walk_costs['wait_gate']
        leg = self.spec[name]
        wait = leg.get('stage2_wait_ms')
        other = leg.get('other_draws')
        limit = gate['max_wait_age_plus_remaining_effective_ms']
        contacts, tails, states, fades = set(),set(),set(),set()
        oldest = 0
        safe_wait = None
        for walk,rows in paths:
            if walk.crossing is None:
                raise Unresolved('exit_not_reached')
            # Require a source cut still within the normal fade. A later
            # sample is not proof that the source actors still exist.
            if not 0<=walk.fade_ms<FADE_MS:
                raise Unresolved('source_fade_unresolved')
            contacts.add(walk.crossing.pts)
            tails.add(walk.index-walk.crossing.update)
            fades.add(walk.fade_ms)
            for f in rows:
                for actor in f.actors:
                    states.add(actor.state)
                    age = f.ms-actor.since if actor.state==1 else 0
                    oldest = max(oldest,age)
                    # Age and already elapsed fade must come from one path.
                    allowed = limit-age-OLD_MS_BEFORE_QUEUE_WAIT+walk.fade_ms
                    safe_wait = allowed if safe_wait is None else min(safe_wait,allowed)
        if not contacts:
            raise Unresolved('missing_exit_support')
        applicable = (edge['source_mode']==gate['source_mode'] and edge['source_reaction_draws']==0
                      and states.issubset(gate['allowed_states_at_cut']))
        safe = limit-oldest if applicable and states else None
        if not applicable:
            safe_wait = None
        cleared = not states or (safe_wait is not None and wait is not None and wait<=safe_wait)
        loads = self.loads[name]
        total = None
        if not cleared:
            status = 'old_motion_unresolved'
        elif other is None:
            status = 'unknown_entry_consumption'
        else:
            status = 'conditional'
            total = sorted({m+d for m in loads for d in other})
        return dict(status=status,contact_pts=sorted(contacts),post_contact_updates=sorted(tails),
                    old_states=sorted(states),safe_remaining_ms=safe,modeled_fade_ms=sorted(fades),
                    safe_stage2_wait_ms=safe_wait,stage2_wait_ms=wait,
                    remaining_old_draws=0 if cleared else None,load_draws=loads,
                    other_draws=other,after_tail_draws=total)

    def arrival(self, approach):
        """Project a private final cut. Do not advance or relabel the last sighting."""
        if approach.exterior_pts is None:
            raise Unresolved('missing_exterior_entry')
        paths = []
        parents = defaultdict(int)
        links = defaultdict(int)
        count = 0
        for lane in approach.lanes:
            w = lane.walk
            rows,_ = approach.model.join(lane.rows,w.pending,w.xyz,[])
            if not rows:
                raise Unresolved('missing_exit_support')
            count += len(rows)
            if count>approach.session.config['branch_budget']:
                raise Unresolved('branch_budget')
            paths.append((w,rows))
            for (y,d),bits in cut_widths(rows).items():
                parents[d] |= bits
                if not lane.sources:  # direct F06 start
                    links[None,y,d] |= bits
                    continue
                supported = 0
                for _,mask,gap in lane.sources:
                    valid = bits & (mask << (gap+y))
                    if valid:
                        links[gap,y,d] |= valid
                        supported |= valid
                if supported!=bits:
                    raise AssertionError('missing F05 support at final cut')
        proof = self.inspect('F06',paths)
        proof['exterior_pts'] = approach.exterior_pts
        proof['load_steps'] = [dict(key=x['key'],draws=x['draws']) for x in self.atlas.first_shrine['loads']]
        proof['pending_updates'] = sorted({len(w.pending) for w,_ in paths})
        proof['link_count'] = sum(b.bit_count() for b in links.values())
        # Only expand small projections for display. The inference uses masks.
        proof['links'] = [dict(f05_end=None if g is None else a-y-g, gap=g, f06_entry=a-y,
                               observed=a, pending=d, tail=a+d)
                          for (g,y,d),b in sorted(links.items()) for a in numbers(b)
                          ] if proof['link_count']<=64 else None
        proof['pending'] = [dict(draws=d,count=b.bit_count(),previous=values(b))
                            for d,b in sorted(parents.items())]
        tail = union(bits<<d for d,bits in parents.items())
        proof['tail_values'] = values(tail)
        proof['min_modeled_with_loads'] = next(numbers(tail))+min(proof['load_draws'])
        if proof['after_tail_draws'] is None:
            return proof,None
        # Only the explicitly independent suffix can be shared between paths.
        return proof,union(approach.model.shift(tail,d) for d in proof['after_tail_draws'])
