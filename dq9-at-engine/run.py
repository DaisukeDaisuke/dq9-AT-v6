"""Run conditional observation and D04M02 first-spawn queries on a JPN ROM."""
import argparse
import base64
from collections import defaultdict
import json
from pathlib import Path
import subprocess

from player.node_domains import read_nodes
from rta_birth_relation import read_groups
from shrine import Branch, Tape, first_spawn, numbers, opportunity, sightings, update


def resources(path, zones):
    from rom.rom_assets import nitro
    rom = Path(path).read_bytes()
    fs = nitro(rom)
    enc = rom[slice(*fs['data/prm/encfld.bin'])]
    gp = rom[slice(*fs['data/pack_lv5/path.gp2'])]
    bridge = Path(__file__).parent / 'rom/gp2_bridge.cjs'
    members = dict(json.loads(subprocess.check_output(['node', str(bridge)], input=gp)))
    result = {}
    for zone in zones:
        key = 'D04P02.bin' if zone == 7402 else f'F{zone-20000:02}P00.bin'
        result[zone] = read_nodes(base64.b64decode(members[key])), read_groups(enc, zone)
    return result


def union(values):
    result = 0
    for bits in values:
        result |= bits
    return result


def gaps(values):
    if not values or any(type(v) is not int or v < 0 for v in values):
        raise ValueError('explicit nonnegative draw alternatives required')
    return sorted(set(values))


def observed(tape, nodes, groups, parents, window):
    # Quantize by identical decisions, not representative coordinates. Retain
    # which original translations each decision supports across updates.
    cache = {}
    result = defaultdict(int)
    for (z, parent), previous in parents.items():
        def translated(xyz):
            x, y, base = xyz
            return x, y, base+z
        steps = tuple(opportunity(nodes, translated(p['xyz']), p['facing'], p['tod'],
                                  p['optional']) for p in window['steps'])
        for match in sightings(nodes, translated(window['player']), window['boxes']):
            for d in gaps(window['tail']):
                key = parent, previous, steps, tuple(sorted(match.items())), d
                if key not in cache:
                    cache[key] = update(tape, nodes, groups, parent, previous, steps, match, d)
                for branch, bits in cache[key].items():
                    result[z, branch] |= bits
    return result


def warp_traces(rom, search):
    """Free floor, one leader. Explicit blocked_updates selects JPN ordering.

    Without it, reproduce the legacy post-move diagnostic only.
    """
    from player.movement import Motion, State, TAU
    from rom.rom_assets import Assets
    assets = Assets(rom)
    warp, = (w for w in assets.entries['D04M02'] if w['source'] == 'D04M01')
    x, y, z = warp['raw']
    motion = Motion(assets)
    ticks, dt, length = search['ticks'], search['true_ms'], search['updates']
    if not 1 <= ticks <= 3 or not 1 <= dt <= 50 or length <= 0:
        raise ValueError('invalid timing hypothesis')
    blocked = search.get('blocked_updates',0)
    if type(blocked) is not int or not 0<=blocked<=length:
        raise ValueError('invalid input gate')
    ordered = 'blocked_updates' in search
    for up in search['up']:
        for down in search['down']:
            if min(up, down) < 0 or blocked + up + down > length:
                raise ValueError('invalid button duration')
            state = State(x, z, warp['facing'], 0)
            target,run = state.yaw,False
            trace = []
            for i in range(length):
                k = i-blocked
                direction = assets.dpad[0] if 0<=k<up else assets.dpad[1] if up<=k<up+down else None
                if not ordered:
                    state = motion.step(state, direction, ticks)
                si, co = map(int, motion.table[(state.yaw << 12) // TAU])
                trace.append((dt, (state.x, y, state.z), (si, 0, co)))
                if ordered:
                    state = motion.step(state,target,ticks,run=run)
                    run = direction is not None
                    if run:
                        target = direction
            yield f'up:{up} down:{down} release', trace


def solve(data, maps, extra_plans=()):
    lo, hi = data['entry_window']
    if not 0 <= lo <= hi or not data['fields']:
        raise ValueError('expected entry search window and observed fields')
    entry = ((1 << (hi-lo+1))-1) << lo
    cap = hi
    for field in data['fields']:
        cap += max(gaps(field['before']))
        cap += sum(3*len(w['steps']) + max(gaps(w['tail'])) for w in field['windows'])
    plans = list(extra_plans)
    for plan in data.get('plans', []):
        trace = []
        for repeat, dt, position, facing in plan['updates']:
            if repeat < 1:
                raise ValueError('invalid repetition')
            trace.extend([(dt, position, facing)] * repeat)
        plans.append((plan['name'], trace))
    if not plans:
        raise ValueError('supply a warp search or explicit plans')
    cap += max(gaps(data['to_shrine'])) + 1 + 2*max(len(trace) for _, trace in plans)
    tape = Tape(data['seed'], cap)
    report = dict(certified=False, scope='conditional_window_first_birth', observations=[])
    for field in data['fields']:
        nodes, groups = maps[field['zone']]
        lo_z, hi_z = field['z_translation']
        if hi_z < lo_z or not field['windows']:
            raise ValueError('expected nonempty pose domain and observations')
        # Each field explicitly asserts a fresh empty occupancy and independent gap.
        entry = union(entry << d for d in gaps(field['before']))
        parents = {(z, Branch(str(field['zone']))): entry for z in range(lo_z, hi_z+1)}
        for window in field['windows']:
            parents = observed(tape, nodes, groups, parents, window)
            entry = union(parents.values())
            report['observations'].append(dict(zone=field['zone'], current=list(numbers(entry)),
                                               translations=len({z for z, _ in parents})))
            if not entry:
                report['status'] = 'no_match_under_assumptions'
                return report
    shrine = union(entry << d for d in gaps(data['to_shrine']))
    nodes, (group,) = maps[7402]
    results = [dict(name=name, **first_spawn(tape, shrine, nodes, group, trace))
               for name, trace in plans]
    best = min((p['worst_ms'] for p in results if p['common']), default=None)
    report.update(shrine_entry=list(numbers(shrine)), plans=results,
                  fastest_common=[p['name'] for p in results if p['common'] and p['worst_ms'] == best],
                  status='conditional_hit' if best is not None else 'unresolved')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rom', type=Path)
    parser.add_argument('query', type=Path)
    args = parser.parse_args()
    query = json.loads(args.query.read_text(encoding='utf-8'))
    zones = {f['zone'] for f in query['fields']} | {7402}
    extra = warp_traces(args.rom, query['warp_search']) if 'warp_search' in query else ()
    print(json.dumps(solve(query, resources(args.rom, zones), extra), ensure_ascii=False, indent=2))
