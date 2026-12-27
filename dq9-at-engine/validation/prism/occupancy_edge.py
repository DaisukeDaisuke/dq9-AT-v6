"""Rank observable proxies for past occupancy, never assume a node was seen."""
from .dag_edge import BAND


LIMIT = 4  # independent of AT population; one outgoing check per track/axis


def targets(splits, passing, failing, tracks, cuts):
    """Find points where opposite forced populations predict opposite tests.

    For an ambiguous AT, different histories can put the same actor inside
    AND outside its old numerical interval. Such an AT cannot vote for either
    side. Masks here schedule image reads only; they are not solution masks.
    """
    ranked = []
    for key, passes in passing.items():
        level, track, axis = key
        f = cuts[level-1]['f']
        # A continuous previous measurement must be available for this test.
        if next(anchors(tracks[track], f, axis), None) is None:
            continue
        fails = failing.get(key, 0)
        inside, outside = passes & ~fails, fails & ~passes
        if not inside or not outside:
            continue
        best = None
        for question, held, free in splits:
            # A match can favour either side. Rank by the smaller of two
            # disjoint groups we could distinguish, not by which side wins.
            gain = max(min((inside & held).bit_count(), (outside & free).bit_count()),
                       min((inside & free).bit_count(), (outside & held).bit_count()))
            if gain and (best is None or gain > best[0]):
                best = gain, question
        if best:
            ranked.append((key, *best))
    answers = {}
    used = set()
    for key, gain, q in sorted(ranked, key=lambda item: (-item[1], item[0])):
        if key[1:] in used:
            continue
        used.add(key[1:])
        answers[key] = dict(f=q['f'], node=q['node'], separated=gain)
        if len(answers) == LIMIT:
            break
    return answers


def anchors(track, f, axis):
    """Earlier clear images, at most 0.4 s, never across a track break."""
    for past in range(f-3, f-13, -3):
        if past not in track:
            break
        point, mode = track[past]
        x, end = (point['x'], 255) if axis == 'x' else (point['y'], 191)
        if mode in ('full', axis) and min(x, end-x) >= BAND:
            yield past
