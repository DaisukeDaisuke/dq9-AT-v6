"""Test first-possible metal births, not sightings, at the SaCQ hall entrance.

Input is first_hall's linked forecast. The optional audit is retrospective
only; neither the command sequences nor their clock partitions use it.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from field import Model, Unresolved
from field_slide import Slide
from player.movement import Motion
from reaction import load_behaviours
from relative_field import clock_cells
from rom.rom_assets import Assets
from run import resources
from shrine import Tape
from .first_hall import KEY, RUNS, SEEDS, forecast
from .first_relative import start
from .verify_first_hall import direct


LIMIT = 91  # ceil(3000 / 33) updates; no second success in this window
METAL = 3


def gates(clock, ticks):
    """One-based first update at each threshold, absent earlier registration."""
    elapsed = clock
    first = None
    for i, t in enumerate(ticks, 1):
        elapsed += t.true_ms
        if first is None and elapsed >= 1000:
            first = i
        if elapsed >= 3000:
            return first, i
    raise Unresolved('short_hall_schedule')


def sequence(name, *, up=26, down=6, back=7):
    # World-space command hypothesis; 0 up, 1 down, 2 left.
    if name == 'skip30':
        return [None]*17 + [0]*10 + [2] + [0]*15 + [1]*6 + [None] + [0]*7
    if name not in ('continuous', 'gap'):
        raise ValueError(name)
    return [0]*up + [1]*down + [None]*(name == 'gap') + [0]*back


def commands(model, entry, name, *, lag=None, **lengths):
    keys = sequence(name, **lengths)
    if len(keys) > LIMIT:
        raise ValueError('command outside planning window')
    walk = start(model, entry)
    result = []
    for i, key in enumerate(keys + [None]*(LIMIT-len(keys)), 1):
        goal = None if key is None else model.motion.dpad[key]
        result.append(walk.command(model, i, goal, ticks=3 if i == lag else 2,
                                   ms=50 if i == lag else 33))
    return result


def first_hit(births, deadline):
    return bool(births and births[0]['f'] == deadline and births[0]['species'] == METAL)


def compare(model, verifier, ticks, entries):
    rows = forecast(model, ticks, entries)
    by_cell = defaultdict(dict)
    for row in rows:
        clock = tuple(row['clock'])
        first, deadline = gates(clock[0], ticks)
        if gates(clock[1], ticks) != (first, deadline):
            raise AssertionError('clock partition crosses a threshold')
        row.update(first=first, deadline=deadline, hit=first_hit(row['births'], deadline))
        by_cell[clock][row['Z']] = row['births']
    # Compare all entry masks, including failures, not just a witness.
    for cell, expected in by_cell.items():
        normalized = {z: [dict(b, xyz=list(b['xyz'])) for b in births]
                      for z, births in expected.items()}
        for c in set(cell):
            actual = direct(verifier, ticks, c, entries)
            if normalized != actual:
                raise AssertionError((cell, c, expected, actual))
    return rows


def bound(model, z, ticks):
    """Upper bound for a single fixed input hitting the first legal update.

    With the same first gate and two consecutive deadlines, the later case
    must make the same draws as the earlier through its last group, but NOT
    draw its species. On the next update it needs group + species, with an
    optional fallback. Thus its species index would differ by 1 or 2.
    """
    if ([(g['id'], g['delay']) for g in model.groups] != [(30, 3)] or
            any(t.pickup != (0,) or not t.generate or t.party for t in ticks)):
        raise Unresolved('unsupported_bound_conditions')
    cells = defaultdict(list)
    for lo, hi in clock_cells(model.groups, [t.true_ms for t in ticks]):
        first, end = gates(lo, ticks)
        cells[first].append((end, hi-lo+1))
    # At most fallback and group on every opportunity, plus one species.
    cap = z+2*max(end-first+1 for first, parts in cells.items() for end, _ in parts)+1
    model.tape.check(1 << z, cap-z)
    metal = [b for b in range(z+1, cap+1) if model.species[30, METAL] >> b & 1]
    if any(b-a <= 2 for a, b in zip(metal, metal[1:])):
        raise Unresolved('nearby_metal_reads')
    for parts in cells.values():
        if len(parts) > 1 and (len(parts) != 2 or abs(parts[0][0]-parts[1][0]) != 1):
            raise Unresolved('non_adjacent_deadlines')
    return dict(last_possible_read=cap, metal=metal,
                max_clock_count=sum(max(size for _, size in parts) for parts in cells.values()))


def common_clocks(rows, entries):
    """Clock cells hitting the deadline for EVERY linked entry, not their union."""
    hits = defaultdict(set)
    for row in rows:
        if row['hit']:
            hits[tuple(row['clock'])].add(row['Z'])
    return sorted(cell for cell, support in hits.items() if entries <= support)


def sensitivity(model, entry, z, name, clock):
    def hit(**options):
        ts = commands(model, entry, name, **options)
        _, deadline = gates(clock, ts)
        return first_hit(direct(model, ts[:deadline], clock, [z])[z], deadline)

    # Move a single slow update, not a free draw. Positions after the nominal
    # deadline would not affect the result and are not counted as successes.
    end = gates(clock, commands(model, entry, name))[1]
    return dict(clock=clock, up=[n for n in range(16, 37) if hit(up=n)],
                down=[n for n in range(3, 11) if hit(down=n)],
                back=[n for n in range(4, 13) if hit(back=n)],
                lag_tested=end, lag_hit=[i for i in range(1, end+1) if hit(lag=i)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'forecast', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--audit', type=Path, help='optional check_first_hall report, post hoc only')
    args = p.parse_args()
    data = json.loads(args.forecast.read_text())
    if data['video'] != RUNS[KEY] or not data.get('review_wing'):
        p.error('expected the SaCQ --review-wing forecast')
    links = data['links']
    z, = {x['Z'] for x in links if x['margin'] == 48}
    linked = sorted({x['Z'] for x in links})
    entries = sorted(set(linked) | {z+1})  # phase control, NOT a new inferred link
    assets = Assets(args.rom)
    entry, = (e for e in assets.entries['D04M02'] if e['source'] == 'D04M01')
    nodes, groups = resources(args.rom, [7402])[7402]
    if [(g['id'], g['delay']) for g in groups] != [(30, 3)]:
        raise Unresolved('unexpected_hall_group')
    args_model = (Tape(SEEDS[RUNS[KEY]], max(entries)+3*LIMIT), nodes, groups,
                  load_behaviours(args.rom))
    motion = Motion(assets)
    model, verifier = Slide(*args_model, motion=motion), Model(*args_model, motion=motion)
    result = dict(video=data['video'], certified=False, links=links, control=z+1,
                  bound=bound(model, z, commands(model, entry, 'continuous')), plans=[])
    print('Z', z, result['bound'])
    for name in ('continuous', 'gap', 'skip30'):
        ts = commands(model, entry, name)
        rows = compare(model, verifier, ts, entries)
        fallback = [t.pts for t in ts if model.selector(t.before.xyz, t.before.facing,
                                                        t.before.home, t.tod).select(set())[1]]
        counts = {a: sum(r['clock'][1]-r['clock'][0]+1 for r in rows if r['Z'] == a and r['hit'])
                  for a in entries}
        # The control and nominal entry must never be treated as independent
        # votes. Keep clock, Z and outcomes together for each action.
        common = {margin: common_clocks(rows, {x['Z'] for x in links if x['margin'] == margin})
                  for margin in sorted({x['margin'] for x in links})}
        plan = dict(name=name, commands=sequence(name), fallback_pose=fallback,
                    stop=ts[-1].xyz, rows=rows, clock_counts=counts, common=common)
        if name != 'skip30':
            plan['sensitivity'] = [sensitivity(verifier, entry, z, name, c) for c in (116, 216, 231)]
        print(name, 'fallback poses', fallback, 'hits by Z', counts, 'common by margin',
              {m: sum(hi-lo+1 for lo, hi in cells) for m, cells in common.items()})
        print('nominal', Counter((r['deadline']-r['first']+1, b['B'], b['node'], b['species'])
                                 for r in rows if r['Z'] == z for b in r['births']))
        result['plans'].append(plan)
    if args.audit:
        audit = json.loads(args.audit.read_text())
        wanted = {(r['Z'], tuple(r['clock'])) for r in audit['rows'] if r['yaw'] and r['margin'] == 48}
        original = {(r['Z'], tuple(r['clock'])): r['births'] for r in data['trials']}
        if not wanted or any(original.get((r['Z'], tuple(r['clock']))) != r['births']
                             for r in audit['rows']):
            p.error('audit does not match forecast')
        for plan in result['plans']:
            plan['retrospective'] = [r for r in plan['rows'] if (r['Z'], tuple(r['clock'])) in wanted]
            if len(plan['retrospective']) != len(wanted):
                raise Unresolved('missing_audited_clock')
            print('post hoc', plan['name'], [(r['clock'], r['deadline'], r['hit'])
                                             for r in plan['retrospective']])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
