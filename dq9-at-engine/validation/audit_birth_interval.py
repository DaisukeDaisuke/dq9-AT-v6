"""Joint support of two consecutive birth samples, retry count and terminal Y."""
from collections import defaultdict

from attempt_slide import event_masks, reverse
from rom_attempts import NONE


def interval_support(plan, seed, z, max_y, birth_no, cap=3000, *, event_counts=None):
    """One-based birth order, not track ID. Count retries before the second
    birth on its own edge, never retries before the first. Optional post-hoc
    event_counts fixes positive event counts (including births and moves)
    per sample, not their widths or draw indices.
    """
    if not 1 <= birth_no < len(plan['tracks']) or not 0 <= z <= cap or max_y < 0:
        raise ValueError('need consecutive births and a valid AT window')
    if event_counts is not None and (len(event_counts) != len(plan['layers']) or
                                     any(n < 0 for n in event_counts)):
        raise ValueError('need one nonnegative count per sample')
    top = min(cap, z + max_y)
    tape, back = reverse(plan, seed, z, top, any_end=True)
    masks = event_masks(plan, tape, z)

    def advance(bits, event):
        width, guard = masks[event]
        return (bits & guard) << width

    # Keep the annotation on the actual state until the terminal sample:
    # suffix feasibility alone would lose which terminal Y was reached.
    frontier = {(j, -1, -1, 0): 1 << z for j, bits in enumerate(back[0]) if bits & (1 << z)}
    result = defaultdict(int)
    for i, layer in enumerate(plan['layers']):
        following = defaultdict(int)
        for (j, start, stop, count), bits in frontier.items():
            state = layer[j]
            rank = state['entry_mask'].bit_count()
            for move, failures, birth, succ in state['edges']:
                step = bits if move == NONE else advance(bits, move)
                limit = plan['attempts_per_sample'] - (birth != NONE)
                required = None if event_counts is None else event_counts[i] - (birth != NONE) - (move != NONE)
                for retries in range(limit + 1):
                    if not step:
                        break
                    a, b = start, stop
                    n = count + (retries if rank == birth_no else 0)
                    out = step if required is None or retries == required else 0
                    if birth != NONE:
                        out = advance(out, birth)
                        if rank == birth_no - 1:
                            a = i
                        elif rank == birth_no:
                            b = i
                    if not succ and out:
                        if not 0 <= a < b:
                            raise ValueError('terminal path lacks requested births')
                        result[a, b, n] |= out
                    for child in succ:
                        viable = out & back[i+1][child]
                        if viable:
                            following[child, a, b, n] |= viable
                    if not failures or retries == limit:
                        break
                    more = 0
                    for event in failures:
                        more |= advance(step, event)
                    step = more
        frontier = following
    return [dict(start=a, stop=b, retries=n,
                 terminal_y=[y for y in range(top-z+1) if bits & (1 << (z+y))])
            for (a, b, n), bits in sorted(result.items())]
