"""Offline ambiguity check for PRISM fragments that move with the party.

No inferred species or AT can trigger this. A possible companion is not
proof that a monster was absent. Only use the recorded part of the map.
"""

from collections import defaultdict

from player.node_domains import Q


def overlaps(tick, slot, spot):
    x, _, z = tick.party[slot]
    dx, dz = x - tick.xyz[0], z - tick.xyz[2]
    # Same scale envelope as micro.observations. A colour peak may be
    # anywhere from the member's head to the foot, not just its centre.
    u, v = (spot["x"] - 128) * Q, (spot["y"] - 110) * Q
    return (
        min(dx * 10, dx * 23) - 10 * Q <= u <= max(dx * 10, dx * 23) + 10 * Q
        and min(dz * 6, dz * 17) - 34 * Q <= v <= max(dz * 6, dz * 17) + 4 * Q
    )


def companions(spots, lanes, size):
    groups = defaultdict(list)
    for f in sorted(spots):
        for s in spots[f]:
            groups[s["id"], s["segment"]].append((f, s))
    result = []
    for (ident, segment), points in groups.items():
        first, last = points[0][0], points[-1][0]
        if len(points) < 6 or last - first < 15:
            continue
        xs = [p["x"] for _, p in points]
        ys = [p["y"] for _, p in points]
        if max(xs) - min(xs) > 24 or max(ys) - min(ys) > 34:
            continue
        # The same follower must explain every point, on every proposed
        # lane. A brief crossing or a stationary party is not enough.
        slots = set(range(size - 1))
        for seq in lanes.values():
            # A repeated display picture can share the preceding update.
            at = {f: seq.get(f, seq.get(f - 1)) for f, _ in points}
            if any(t is None for t in at.values()):
                slots.clear()
                break
            a, b = at[first].xyz, at[last].xyz
            if (a[0] - b[0]) ** 2 + (a[2] - b[2]) ** 2 < (3 * Q) ** 2:
                slots.clear()
                break
            slots = {i for i in slots if all(overlaps(at[f], i, s) for f, s in points)}
        if slots:
            result.append(
                dict(
                    id=ident,
                    segment=segment,
                    last=last,
                    samples=len(points),
                    followers=sorted(i + 1 for i in slots),
                )
            )
    return result


def measured(spots, withheld):
    skip = {(row["id"], row["segment"]) for row in withheld}
    if not skip:
        return spots
    return {
        f: kept
        for f, points in spots.items()
        if (kept := [s for s in points if (s["id"], s["segment"]) not in skip])
    }
