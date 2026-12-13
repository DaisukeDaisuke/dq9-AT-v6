"""Chapter 39: bounded Q12 precondition check, no emulator or observed AT."""
from math import isqrt
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from player.movement import Motion, PI, State, bounds, q
from player.node_domains import node_at, read_nodes
from rom.rom_assets import Assets
from rta_node_input import resources


Q = 4096
H, M, S = 17, 18, 16
X = 42 * Q + Q // 2


def trial(nodes, z):
    """Single member, empty field, facing -Z; selection only, not birth."""
    position = (X, Q, z)
    home = nodes[node_at(nodes, position)]
    assert home['id'] == H and [nodes[i]['id'] for i in home['adj']] == [M, S]

    def metric(node):
        # src/rom_geometry.hpp: distance, normalize, inner with (0,0,-4096).
        dx, dy, dz = [a*Q-b for a, b in zip(node['xyz'], position)]
        sq = dx*dx + dy*dy + dz*dz
        root = isqrt(sq << 2)
        factor = ((1 << 56) // sq) * root
        return (root+1) >> 1, -((factor*dz + (1 << 44)) >> 45)

    distance, self_score = metric(home)
    scores = [(metric(nodes[i])[1], nodes[i]['id']) for i in home['adj']]
    if distance > 5*Q:
        scores.append((self_score, H))
    score, winner = max(scores, key=lambda pair: pair[0])  # first on ties
    assert score > 0  # no fallback in this example
    return distance, winner


def main(rom):
    motion = Motion(Assets(rom))
    _, _, scale, graph, _ = resources(rom, 'F01', 'F01P00.bin')
    assert scale == Q
    with TemporaryDirectory() as directory:
        path = Path(directory)/'path'
        path.write_bytes(graph)
        nodes = read_nodes(path)

    def trace(z, ticks):
        state = State(X, z, PI, 0)
        positions = [z]
        for k in ticks:
            state = motion.step(state, PI, k)
            assert state.x == X
            positions.append(state.z)
        return positions

    # The move is translation invariant only on this free-floor subcase.
    ticks = (2, 2, 2)
    offsets = trace(0, ticks)
    markers = (-7, -7, -7, -8)
    intervals = [(lo-d, hi-d) for m, d in zip(markers, offsets)
                 for lo, hi in [bounds(m, scale)]]
    lo = max(a for a, _ in intervals)
    hi = min(b for _, b in intervals)
    assert (lo, hi) == (-32607, -32288)
    spans = []
    for z0 in range(lo, hi+1):
        zs = trace(z0, ticks)
        assert tuple(q(z, scale) for z in zs) == markers
        distance, winner = trial(nodes, zs[-1])
        if not spans or spans[-1][0] != winner:
            spans.append([winner, z0, z0])
        spans[-1][2] = z0
    assert spans == [[S, -32607, -32391], [H, -32390, -32288]]
    print('node, initial z range:', spans)
    for z0, schedule in [(-32391, ticks), (-32390, ticks),
                         (-32451, ticks), (-32451, (3, 3))]:
        zs = trace(z0, schedule)
        print(z0, schedule, 'final z:', zs[-1], 'distance, node:', trial(nodes, zs[-1]))

    # Additional synthetic marker at update 19, not evidence available at 3.
    later = trace(0, (2,)*19)[-1]
    a, b = bounds(-11, scale)
    narrowed = max(lo, a-later), min(hi, b-later)
    assert narrowed == (-32607, -32452)
    print('with later marker -11:', narrowed)


if __name__ == '__main__':
    main(sys.argv[1])
