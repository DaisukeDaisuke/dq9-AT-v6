"""Apply the given recording's tape to a saved seed-free DAG, edge by edge.

Independent of Slide.join. Compare exact AT sets at equal video cuts. For
F06 this checks the field conditional on the supplied handoff, not the gap.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from rta_birth_relation import raw_tape
from run import union
from .seeded_passage import RUNS, SEEDS


def attach(graph, seed, entry):
    if graph['format'] != 'relative-field-1' or not entry:
        raise ValueError('need a relative graph and nonempty entry')
    vs = graph['vertices']
    tape = np.asarray(raw_tape(seed, entry.bit_length()-1+max(v[1] for v in vs)))
    masks = {}
    for ident, word in graph['domains'].items():
        allowed = np.unpackbits(np.frombuffer(int(word, 16).to_bytes(4096, 'little'),
                                              np.uint8), bitorder='little')
        masks[int(ident)] = int.from_bytes(np.packbits(allowed[tape], bitorder='little'), 'little') & ~1
    starts = []
    for f, y, _, edges in vs:
        if not edges and (y or f != -1):
            raise ValueError('unexpected new origin')
        supported = 0 if edges else entry
        for parent, guards in edges:
            zs = starts[parent]
            for j, ident in guards:
                if not 1 <= j <= y:
                    raise ValueError('guard outside consumed prefix')
                zs &= masks[ident] >> j
            supported |= zs
        starts.append(supported)
    return union(starts[i] << vs[i][1] for _, roots in graph['roots'] for i in roots)


def check(linked, relative):
    video = RUNS[relative['run']]
    seed = SEEDS[video]
    if linked['video'] != video or int(linked['seed'], 0) != seed or linked['start'] != relative['start']:
        raise ValueError('wrong recording or origin')
    for name in ('geometry', 'anchor', 'marker', 'short_touch', 'delta', 'tod', 'bias'):
        if linked['options'][name] != relative['options'][name]:
            raise ValueError(f'different field conditions: {name}')
    if relative['options']['clock'] is not None or relative['options']['no_monsters']:
        raise ValueError('not the full observed clock domain')
    lo, hi = linked['window']
    for name in ('F05', 'F06'):
        scene = relative[name]
        if not scene.get('dag'):
            print(video, name, scene['status'], 'no graph')
            continue
        initial = ((1 << (hi-lo+1))-1) << lo if name == 'F05' else int(linked['handoff']['bits'], 16)
        sample = scene['cuts'][-1]['f']
        cut, = [c for c in linked[name]['cuts'] if c['f'] == sample]
        if scene['first'] != linked[name]['first'] or cut['observed'] != scene['cuts'][-1]['observed']:
            raise ValueError('observation mismatch')
        current = attach(scene['dag'], seed, initial)
        if current != int(cut['bits'], 16):
            raise AssertionError(f'AT set mismatch: {name} f={sample}')
        print(video, name, sample, current.bit_count(), 'identical')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('linked', type=Path)
    p.add_argument('relative', type=Path)
    args = p.parse_args()
    check(json.loads(args.linked.read_text()), json.loads(args.relative.read_text()))
