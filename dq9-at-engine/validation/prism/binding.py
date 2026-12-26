"""Attach a V2 species proposal to a current spot only with fresh support.

The optional segment is a hypothesis about correspondence, NOT a birth id.
A solver must also allow an unrelated sighting or a false positive.
"""
from .confirm import supported_ids


class Binding:
    def __init__(self):
        self.active = {}

    def step(self, row):
        f = row['f']
        self.active = {k: v for k, v in self.active.items() if f - v[0] <= 9}
        for spot in row['spots']:
            key = spot['id']
            ids = set(spot['confirm'])
            now = supported_ids(spot['counts'])
            spot.update(bound=[], segment=None)
            if not ids & now:
                # Old votes may refer to a different body. Do not turn a
                # missing pigment into evidence against a particular species.
                continue
            _, start, common = self.active.get(key, (f, f, ids))
            common = common & ids
            if not common:
                start, common = f, ids
            self.active[key] = f, start, common
            # Keep alternatives, including the species with no custom cue.
            # The running intersection is only a check on the proposed link.
            spot.update(bound=sorted(ids), segment=start)
        return row
