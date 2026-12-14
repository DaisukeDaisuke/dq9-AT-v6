"""Chapter 55: reproduce a same-parent fork and controls on qJJclQfjXu8.

The probe of arrival uses a deliberately hypothetical bridge. Neither that
number nor the selected witness is an observation or an input to replay.
"""
from collections import defaultdict
from copy import copy
from dataclasses import replace
import json
from pathlib import Path

from live import Online, arrival
from reaction import load_behaviours
from run import resources, union, warp_traces
from shrine import numbers
from player.movement import Motion, State, TAU
from rom.rom_assets import Assets
from validation.entry_motion import FPS, START, capture, direction, route
from validation.read_spacing import inputs, intervals, merge, project, replay, short_intervals


def fork(entry, cuts, session):
    """Find a common left row with two different reads of the same final actor."""
    last = cuts[-1]
    prior, _ = project(entry, cuts[:-1], session.config['tail'], exclude=intervals(cuts))
    alternatives = defaultdict(dict)
    for parent, reads, branch, mask, match in last.edges:
        if any(short_intervals(branch, last.delays)):
            continue
        born = tuple(a for a in branch.actors if a.born_at > cuts[-2].pts)
        target, = [a for a in born if a.node in match]
        for ages, bits in reads.items():
            key = parent, ages
            left = union(prior.get(key, {}).values()) & bits & (mask >> branch.y)
            if left:
                alternatives[key, target][born] = (left, branch.y)
    for (key, target), cases in alternatives.items():
        for first, (p, y) in cases.items():
            for second, (q, z) in cases.items():
                if not p & q or y >= z:
                    continue
                start = next(numbers(p & q))
                ages = next(h for h, bits in prior[key].items() if bits & (1 << start))
                def describe(born, draws):
                    b = start + draws - target.age
                    return dict(births=[(a.node, a.born_at) for a in sorted(born, key=lambda a:a.born_at)],
                                B=b, raw=session.tape.raw[b], before_tail=start + draws)
                return dict(previous=start, path=key[0].path, reads=[start-a for a in ages],
                            occupied=[a.node for a in key[0].actors], hidden_ages=key[1],
                            cases=[describe(first, y), describe(second, z)])
    raise ValueError('no shared parent with different reads')


def controls(rom, session, witness):
    # Use only the four control traces, NOT the example seed, entry or gap.
    path = Path(__file__).resolve().parents[1] / 'examples' / 'conditional.json'
    plans = list(warp_traces(rom, json.loads(path.read_text())['warp_search']))
    trial = copy(session)
    a, b = (case['before_tail'] for case in witness['cases'])
    trial.bits = 1 << a
    result = dict(original=arrival(session, []), singleton=arrival(trial, plans))
    trial.config = dict(session.config, to_shrine=[29])  # sensitivity example only
    result['without_plans'] = arrival(trial, [])
    result['if_total_29'] = []
    for bits in (1 << a, 1 << b, (1 << a) | (1 << b)):
        trial.bits = bits
        action = arrival(trial, plans)
        result['if_total_29'].append(dict(A=list(numbers(bits)), status=action['status'],
                                          first_only=action['fastest']))
    return result


def paths(rom, video, end):
    """Chapter 54's two constant-height runs, with no sample after the last cut."""
    assets = Assets(rom)
    motion = Motion(assets)
    entry = route(rom, assets)['F06']
    x, y, z = entry['xyz']
    first = None
    states = [State(x, z, entry['yaw_signed'] % TAU, 0)] * 2
    result = [{}, {}]
    for i, image in capture(video):
        pts = START + i / FPS
        if not 4718 <= pts <= end:
            continue
        target = direction(image[:, 256:])
        if first is None:
            if target is None:
                continue
            first = i
        if target is None:
            raise ValueError('missing direction within the tested arrow run')
        j = (i - first) % 2
        states[j] = motion.step(states[j], target, 2)
        for path, s in zip(result, states):
            si, co = map(int, motion.table[(s.yaw << 12) // TAU])
            path[round(pts, 6)] = ((s.x, s.z), (si, 0, co))
    return y, result


class WithMotion(Online):
    def __init__(self, maps, config, rules, path):
        super().__init__(maps, config, rules)
        self.path = path

    def facing_at(self, t):
        if self.zone == 'F06':
            return self.path[round(t, 6)][1]
        return super().facing_at(t)

    def observe(self, name, now, marker, objects, **kwargs):
        if name == 'F06' and marker is not None:
            self.config['offsets'] = [[0, 0]]
            (x, z), _ = self.path[round(now, 6)]
            marker = ((x, x), (z, z))
        return super().observe(name, now, marker, objects, **kwargs)


def last_edges(cuts):
    """Final F06 window. Report pre-tail supports, not disjoint path counts."""
    groups = defaultdict(int)
    for _, _, branch, mask, _ in cuts[-1].edges:
        # On this route F06 node indices equal IDs.
        births = tuple((a.node, round(a.born_at, 3), a.observed) for a in
                       sorted(branch.actors, key=lambda a: a.born_at) if a.born_at > cuts[-2].pts)
        groups[births, branch.y] |= mask
    return [dict(births=b, draws=y, pre_tail=bits.bit_count()) for (b, y), bits in sorted(groups.items())]


def compare(entry, cuts, tails, baseline):
    layer, _ = project(entry, cuts, tails, verify=True)
    timed, _ = project(entry, cuts, tails, exclude=intervals(cuts))
    current = union(merge(layer.values()).values())
    limited = merge(timed.values())
    return dict(last=last_edges(cuts), A=current.bit_count(), added=(current & ~baseline).bit_count(),
                lost=(baseline & ~current).bit_count(), interval_A=union(limited.values()).bit_count(),
                interval_B=union(v >> h[-1] for h, v in limited.items()).bit_count())


def cases(rom, config, rows, video):
    maps = resources(rom, [20005, 20006, 7402])
    rules = load_behaviours(rom)
    session = Online(maps, config, rules)
    entry, cuts = replay(session, rows)
    phases = [c.phase for c in cuts]
    if len(cuts) != 9 or round(cuts[-1].pts, 3) != 4733.2 or 'to_shrine' in config:
        raise ValueError('expected chapter 52 missing-bridge case')
    witness = fork(entry, cuts, session)
    result = dict(certified=False, witness=witness, controls=controls(rom, session, witness),
                  last=last_edges(cuts), common_with_previous=(session.bits & union(cuts[-2].expected.values())).bit_count())
    prefix = [row for row in rows if row['pts'] <= cuts[-1].pts]
    tails = config['tail']
    for indices in ((8,), (5, 6)):
        chosen = [0.9 if i in indices else phase for i, phase in enumerate(phases)]
        left, variant = replay(Online(maps, dict(config), rules), prefix, check_saved=False, phases=chosen)
        report = compare(left, variant, tails, session.bits)
        if indices == (5, 6):
            # Positive manual evidence: assuming the purple figure already at
            # the left edge is track 10, only THAT actor must exist by 4721.4.
            early = [e for e in variant[5].edges if all(a.born_at <= 4721.4
                     for a in e[2].actors if a.node in e[4])]
            variant[5] = replace(variant[5], edges=early)
            _, log = project(left, variant, tails, exclude=intervals(variant))
            report['interval_A_with_early_sighting'] = log[-1]['A']
        result['phase_0.9_at_' + '_'.join(str(i+1) for i in indices)] = report
    if video:
        height, runs = paths(rom, video, cuts[-1].pts)
        if height != config['height']['F06']:
            raise ValueError('expected F06 entry height')
        for i, path in enumerate(runs):
            other = WithMotion(maps, dict(config), rules, path)
            left, variant = replay(other, prefix, check_saved=False, phases=phases)
            result[f'F06_motion_{i}'] = compare(left, variant, tails, session.bits)
    return result


if __name__ == '__main__':
    parser = inputs(__doc__)
    parser.add_argument('--video', type=Path, help='also compare chapter 54 fixed entry paths')
    args = parser.parse_args()
    with args.log.open(encoding='utf-8') as f:
        rows = list(map(json.loads, f))
    print(json.dumps(cases(args.rom, json.loads(args.scenario.read_text()), rows, args.video), indent=2))
