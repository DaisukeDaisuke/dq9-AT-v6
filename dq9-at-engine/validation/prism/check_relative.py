"""Audit saved first-passage relations against the ROM-checked encounter tables.

No random sequence or synthetic observations. Propagate one relative word at
one time; the resulting marginal unions are diagnostics, never a new graph.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .audit import ranges
from .palettes import tables


def check(result, db):
    graph = result['dag']
    if not graph or graph['format'] != 'relative-field-1':
        raise ValueError('need --save-dag')
    vertices = graph['vertices']
    domains = {int(i): int(v, 16) for i, v in graph['domains'].items()}
    full = (1 << 32768)-1
    for i, (f, y, tracks, edges) in enumerate(vertices):
        if not edges and (f != -1 or y != 0):
            raise ValueError('disconnected source')
        for parent, guards in edges:
            if not 0 <= parent < i or vertices[parent][1] > y:
                raise ValueError('non-topological edge')
            if any(not 0 < j <= y or not 0 < domains[g] <= full for j, g in guards):
                raise ValueError('invalid raw guard')
    endings = {vertices[i][1] for _, roots in graph['roots'] for i in roots}
    if endings != set(result['cuts'][-1]['y']) or endings != {r[0] for r in result['joint']}:
        raise ValueError('inconsistent terminal Y')
    expected = defaultdict(int)
    for track, cases in result['bindings'].items():
        for j, group, sid, _, _ in cases:
            for lo, hi in ranges(db[group], [sid]):
                expected[int(track), j] |= ((1 << (hi-lo))-1) << lo
    checks = 0
    for j in {j for _, j in expected}:
        support = []
        for _, _, tracks, edges in vertices:
            raw = 0 if edges else full
            for parent, guards in edges:
                allowed = support[parent]
                for offset, g in guards:
                    if offset == j:
                        allowed &= domains[g]
                if not allowed:
                    raise ValueError('empty reread on edge')
                raw |= allowed
            support.append(raw)
            for track, offset in tracks:
                if offset == j:
                    if raw & ~expected[track, j]:
                        raise ValueError('missing species guard')
                    checks += 1
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('enc', type=Path)
    parser.add_argument('files', type=Path, nargs='+')
    args = parser.parse_args()
    db = tables(args.enc)
    for path in args.files:
        run = json.loads(path.read_text())
        for key in ('F05', 'F06'):
            result = run[key]
            print(path.name, key, result['status'],
                  check(result, db) if result['status'] == 'RELATIVE' else 'no surviving graph')
