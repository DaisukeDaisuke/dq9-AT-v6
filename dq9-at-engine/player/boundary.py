"""Observed map evidence is not proof of field initialization.

Relative frame 1 is the capture start, not an observed entry or timer start.
None is an unbounded end of a time domain. The current concrete generator
only expands the old recorded-entry subcase; the other domains survive.
"""

def entry_boundary(result):
    obs=result.get('observations',[]); entry=result.get('entry')
    visible=next((i for i,o in enumerate(obs) if o.get('map')),None)
    lit=next((i for i,o in enumerate(obs) if not o.get('black',False)),None)
    candidates=sorted({k for o in obs if o.get('map') for k in o['map']['map_candidates']})
    anchored=bool(entry and entry.get('status')=='unique_static_candidate_not_observed_source'
                  and visible is not None and lit is not None and 2<=lit<=visible)
    changed=bool(anchored and any(o.get('map') and entry['map'] not in o['map']['map_candidates'] for o in obs[visible:]))
    upper=None if visible is None else visible+1
    # These bounds are conditional on a new entry into the first observed
    # lifetime. They do not say that the timer started at the first map image.
    common=dict(frame=1,first_lit_frame=None if lit is None else lit+1,
                first_map_frame=upper,entry=entry,map_candidates=candidates,
                entry_frame_domain=[None,upper],start_frame_domain=[None,None],
                time_constraints=['e <= s','s <= birth <= observation for a new-entry birth'],
                lifetime_hypotheses=['new_entry','continuation','paused_then_continued'],
                unknown_history_unresolved=True)
    if anchored and not changed:
        return dict(common,kind='entry_hypothesis',virtual_origin=1,
                    reason='recorded entry candidate, not a proved initialization')
    return dict(common,kind='unresolved_history',virtual_origin=None,
                reason='map changes require separate lifetime hypotheses' if changed
                else 'entry or earlier trajectory not observed; do not initialize empty')


def latest_start_for_birth(updates, birth, threshold):
    """Necessary upper bound on s for a possible successful birth.

    updates is a complete hypothesized list of (frame, clock_enabled, ms)
    up to birth. If it cannot supply the threshold, earlier history is
    needed; return None rather than declaring the birth impossible.
    Resets and non-clock guards may require a still earlier start.
    """
    if threshold<=0:
        raise ValueError('positive threshold required')
    if any(ms<0 for _,_,ms in updates) or any(a[0]>=b[0] for a,b in zip(updates,updates[1:])):
        raise ValueError('ordered nonnegative time schedule required')
    total=0
    for f,enabled,ms in reversed(updates):
        if f<=birth and enabled:
            total+=ms
            if total>=threshold:
                return f
    return None