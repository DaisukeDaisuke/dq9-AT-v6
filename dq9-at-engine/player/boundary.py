"""Entry is a *conditional* boundary, not proof from an empty-looking screen.

An arbitrary capture start cannot initialize the encounter field to empty.
The current solver supports a single recorded entry hypothesis; unresolved
non-entry histories are not represented by its finite candidate table.
"""

def entry_boundary(result):
    obs=result['observations']; entry=result.get('entry')
    if not obs or not entry or entry.get('status')!='unique_static_candidate_not_observed_source':
        raise ValueError('No entry anchor: unknown previous occupancy; capture the map entry, do not reset nodes at capture start')
    visible=next((i for i,o in enumerate(obs) if o['map']),None)
    lit=next((i for i,o in enumerate(obs) if not o.get('black',False)),None)
    if visible is None or lit is None or lit<2 or lit>visible:
        raise ValueError('No recorded initial black-to-map transition; unknown occupancy')
    # Fade alone is not a proof of entry (menu/battle/fade can look similar).
    for o in obs[visible:]:
        if o['map'] and entry['map'] not in o['map']['map_candidates']:
            raise ValueError('Map change after entry; multiple entry epochs not supported')
    return dict(kind='entry_hypothesis', frame=1, first_lit_frame=lit+1,
                first_map_frame=visible+1, entry=entry,
                unknown_history_unresolved=True)