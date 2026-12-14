"""Chapter 55. Offline audit of accepted Online edges, not AT-by-AT replays.

Keep the actual parent and hidden ages until after all observation joins.
Interval tests assume that PTS differences equal accumulated generation ms
between successes. They neither certify this clock nor choose new phases.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path

from consumers import entry_draws
from run import union
from shrine import Branch, numbers


def shift(ages, delta):
    return tuple(a + delta for a in ages)


def merge(rows):
    result = defaultdict(int)
    for row in rows:
        for ages, bits in row.items():
            result[ages] |= bits
    return result


def cross_map(rows, gap):
    result = defaultdict(int)
    for ages, bits in merge(rows).items():
        for d in gap:
            result[shift(ages, d)] |= bits << d
    return result


def short_intervals(branch, delays):
    births = sorted(branch.actors, key=lambda a: a.born_at)
    for a, b in zip(births, births[1:]):
        if round(b.born_at - a.born_at, 6) < max(1, delays[b.group]):
            yield (a.born_at, b.born_at, b.group)


def extend(previous, edges, tails):
    """Rows are keyed by (spatial vertex, hidden ages). Values map the ages
    of first reads, in observation order, to supporting current AT bits.
    Simultaneous first reads are ordered by birth, not detector score.
    """
    result = defaultdict(lambda: defaultdict(int))
    labels = set()
    for parent, reads, branch, mask, match in edges:
        old = {a.node: i for i, a in enumerate(parent.actors)}
        new = sorted((a for a in branch.actors if a.node in match and
                      (a.node not in old or not parent.actors[old[a.node]].observed)),
                     key=lambda a: a.born_at)
        labels.add(tuple((a.group, a.observed) for a in new))
        vertex = Branch(branch.path, tuple(replace(a, age=0) for a in branch.actors))
        for ages, bits in reads.items():
            supported = bits & (mask >> branch.y)
            if not supported:
                continue

            def age(a):
                return a.age + (ages[old[a.node]] if a.node in old else 0)

            added = tuple(age(a) for a in new)
            for tail in tails:
                key = tuple(0 if a.observed else age(a) + tail for a in branch.actors)
                delta = branch.y + tail
                for history, prior in previous.get((parent, ages), {}).items():
                    shared = prior & supported
                    if shared:
                        result[vertex, key][shift(history, delta) + shift(added, tail)] |= shared << delta
    if len(labels) > 1:
        raise ValueError('different first-read labels: cannot compare as one sequence')
    return result, next(iter(labels), ())


def summarize(rows):
    """Condition on actual suffixes of draw spacings, never independent marginals."""
    if not rows:
        return None
    width, = {len(h) for h in rows}
    if width == 0:
        raise ValueError('no first reads')
    by_gap = defaultdict(int)
    for ages, bits in rows.items():
        gaps = tuple(a - b for a, b in zip(ages, ages[1:]))
        by_gap[gaps] |= bits >> ages[-1]
    b = union(by_gap.values())
    suffixes = []
    for n in range(width):
        grouped = defaultdict(int)
        for gaps, bits in by_gap.items():
            grouped[gaps[len(gaps)-n:]] |= bits
        sizes = Counter(bits.bit_count() for bits in grouped.values())
        suffixes.append(dict(length=n, patterns=len(grouped), distinct_B_histogram=dict(sorted(sizes.items()))))
    return dict(A=union(rows.values()).bit_count(), B=b.bit_count(),
                d=sorted({h[-1] for h in rows}), suffixes=suffixes)


@dataclass
class Cut:
    pts: float
    phase: float
    edges: list
    gap: list
    delays: dict
    expected: dict
    matches: list


def replay(session, records, *, check_saved=True, phases=None):
    """Capture only the edges actually joined, before dropping known ages."""
    config = session.config
    if 'pickup' in config:
        raise ValueError('audit expects the chapter 52 case without scheduled pickups')
    entry = session.bits
    zone = None
    cuts = []
    for row in records:
        edges = []
        now, name = row['pts'], row['map']
        if phases and row['at']:
            config['phase_seconds'] = [phases[len(cuts)]]
        status = session.observe(name, now, row['player_xz'], row['objects'],
                                 on_join=lambda *edge: edges.append(edge))
        if check_saved:
            saved = row['at']
            if ((status is None) != (saved is None) or
                    status and any(saved[k] != v for k, v in json.loads(json.dumps(status)).items())):
                raise ValueError(f'saved replay differs at {now}')
        if not status:
            continue
        if status['status'] != 'conditional':
            raise ValueError(f'unresolved update at {now}: {status}')
        nodes, groups = session.maps[20000 + int(name[1:])]
        gap = []
        if name != zone:
            gap = [0] if zone is None else entry_draws(config['gaps'][zone + '>' + name])
            zone = name
        expected = {(p, ages): bits for p, rows in session.parents.items() for ages, bits in rows.items()}
        matches = sorted({tuple(nodes[n]['id'] for n in match) for *_, match in edges})
        cuts.append(Cut(now, config['phase_seconds'][status['phase_retry']], edges, gap,
                        {g['id']: g['delay'] for g in groups}, expected, matches))
    if not cuts:
        raise ValueError('no updates')
    return entry, cuts


def project(entry, cuts, tails, *, exclude=(), fixed_gap=None, verify=False):
    """Restrict the saved graph, without retrying a different phase on failure."""
    layer = {(None, ()): {(): entry}}
    logs = []
    for index, cut in enumerate(cuts):
        if cut.gap:
            gap = [fixed_gap] if index and fixed_gap is not None else cut.gap
            initial = cross_map(layer.values(), gap)
            layer = {(parent, ()): initial for parent, *_ in cut.edges}
        edges = cut.edges
        if exclude:
            edges = [e for e in edges if not exclude.intersection(short_intervals(e[2], cut.delays))]
        layer, labels = extend(layer, edges, tails)
        current = {k: union(r.values()) for k, r in layer.items()}
        if verify and current != cut.expected:
            raise AssertionError(f'lost AT or hidden-age correlation at {cut.pts}')
        logs.append(dict(pts=round(cut.pts, 3), phase=cut.phase, new=labels,
                         A=union(current.values()).bit_count()))
    return layer, logs


def intervals(cuts):
    return {s for cut in cuts for e in cut.edges for s in short_intervals(e[2], cut.delays)}


def audit(entry, cuts, tails):
    layer, logs = project(entry, cuts, tails, verify=True)
    short = intervals(cuts)
    limited, timed = project(entry, cuts, tails, exclude=short)
    for row, cut, test in zip(logs, cuts, timed):
        row.update(matches=cut.matches, interval_A=test['A'])
    individually = []
    for s in sorted(short):
        _, subset = project(entry, cuts, tails, exclude={s})
        individually.append(dict(interval=s, final_A=subset[-1]['A']))
    constants = {}
    for d in tails:
        trial, _ = project(entry, cuts, [d])
        constants[d] = list(numbers(union(merge(trial.values()).values())))
    gap, = [c.gap for c in cuts[1:] if c.gap]
    by_gap = {d: project(entry, cuts, tails, fixed_gap=d)[1][-1]['A'] for d in gap}
    return dict(certified=False, updates=logs, full=summarize(merge(layer.values())),
                intervals=summarize(merge(limited.values())), exclude_only=individually,
                constant_tail=constants, fixed_gap_counts=by_gap)


def inputs(description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    for arg in ('rom', 'scenario', 'log'):
        parser.add_argument(arg, type=Path)
    return parser


if __name__ == '__main__':
    from live import Online
    from reaction import load_behaviours
    from run import resources

    args = inputs().parse_args()
    config = json.loads(args.scenario.read_text(encoding='utf-8'))
    session = Online(resources(args.rom, [20005, 20006]), config, load_behaviours(args.rom))
    with args.log.open(encoding='utf-8') as f:
        entry, cuts = replay(session, map(json.loads, f))
    print(json.dumps(audit(entry, cuts, config['tail']), indent=2))
