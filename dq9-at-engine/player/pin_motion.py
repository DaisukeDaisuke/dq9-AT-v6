"""JPN solo field motion candidates from ROM entry and ordered pin observations.

Independent of the legacy position PoC, AT, monster labels and field solver.
An input is latched after movement. One sample per update is a hypothesis.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby


ONE = 4096
PI = 0x3244
TURN = 0x324
SPEED = 0x189
ACCEL = 0x28


def pixel(raw, scale):
    fixed = (raw*scale + ONE//2) // ONE
    return fixed//ONE if fixed >= 0 else -((-fixed)//ONE)


@lru_cache(maxsize=8192)
def interval(p, scale):
    """Inclusive inverse of the multiply and truncation in 02024518.

    Negative p has an open lower endpoint. Pixel zero spans both signs.
    """
    if scale <= 0:
        raise ValueError('invalid ROM scale')
    low = p*ONE - (ONE-1 if p <= 0 else 0)
    high = p*ONE + (ONE-1 if p >= 0 else 0)
    return ((low*ONE-ONE//2+scale-1)//scale, ((high+1)*ONE-ONE//2-1)//scale)


def angle_delta(yaw, target):
    d = target-yaw
    if abs(d) <= PI:
        return d
    return d-2*PI if d > 0 else d+2*PI


@dataclass(frozen=True, slots=True)
class Pose:
    x: int
    z: int
    yaw: int
    speed: int
    target: int
    running: bool

    @classmethod
    def entrance(cls, entry):
        yaw = entry['facing'] % (2*PI)
        return cls(entry['raw'][0], entry['raw'][2], yaw, 0, yaw, False)


def advance(p, command, table, ticks=2, *, speed_limit=SPEED):
    """020332ac -> 02033710 -> 0203348c, normal flat branch only."""
    if not 0 <= ticks <= 3:
        raise ValueError('invalid tick count')
    turn = TURN*ticks
    yaw = (p.yaw+min(turn, max(-turn, angle_delta(p.yaw, p.target)))) % (2*PI)
    residual = abs(angle_delta(yaw, p.target))
    limit = (speed_limit*(ONE-(residual*ONE+PI//2)//PI)+ONE//2)//ONE
    distance = max(0, min(limit, p.speed))*ticks
    si, co = table[yaw*ONE//(2*PI)]
    x = p.x+(int(si)*distance+ONE//2)//ONE
    z = p.z+(int(co)*distance+ONE//2)//ONE
    change = ACCEL*ticks
    if p.running:
        speed = p.speed+change if p.speed < speed_limit else max(speed_limit, p.speed-change)
    else:
        speed = p.speed-change if p.speed > 0 else 0
    # Key release stops acceleration. It does not set a new target direction.
    target = p.target if command is None else command % (2*PI)
    return Pose(x, z, yaw, speed, target, command is not None)


def residual(p, pin, scale):
    """Distance outside each measured pixel's preimage, in map pixels."""
    dx, dz = interval(pin[0], scale), interval(pin[1], scale)
    unit = scale/(ONE*ONE)
    return (unit*max(0, dx[0]-p.x, p.x-dx[1]), unit*max(0, dz[0]-p.z, p.z-dz[1]))


@dataclass(frozen=True, slots=True)
class Path:
    start: int
    bias: int
    score: float
    poses: tuple   # entry, then one pose per input
    commands: tuple
    contact: int | None = None


def loss(before, after, previous, current, scale):
    """A change constrains BOTH sides of a crossing, not the pixel centre.

    This is a robust ranking cost, not a certified rejection criterion.
    Do not invent an exact crossing time across missing observations.
    """
    if current is None:
        return 0.
    err = residual(after, current, scale)
    value = sum(min(e*e, 4.) for e in err)
    if previous is not None and previous != current:
        old = residual(before, previous, scale)
        for i in range(2):
            if current[i] != previous[i]:
                value += min(old[i]**2+err[i]**2, 4.)
    return value


def blocks(cues):
    """Possible correction points: every 32 touch samples, or a pin edge
    during a pad run. Defer pruning a short dropout through the next touch.
    """
    start = 0
    for touch, group in groupby(cues, lambda c: c.angle is not None):
        run = list(group)
        cuts = [0]
        if touch:
            cuts.extend(range(32, len(run), 32))
        elif len(run) > 12:
            last = None
            for i, cue in enumerate(run):
                if cue.pin is not None:
                    if last is not None and cue.pin != last:
                        cuts.append(i)
                    last = cue.pin
        cuts.append(len(run))
        for a, b in zip(cuts, cuts[1:]):
            yield start+a, start+b, touch, not touch and len(run) <= 12 and start+b < len(cues)
        start += len(run)


def extend(parent, cues, begin, end, bias, key, scale, table, exit_box, height, cadence=None):
    p = parent.poses[-1]
    score = parent.score
    poses, commands = [], []
    touch = cues[begin].angle is not None
    if touch:
        score += .025*((bias-parent.bias)/64)**2
    elif parent.commands and key != parent.commands[-1]:
        score += .15
    for j in range(begin, end):
        c = cues[j]
        command = (c.angle+bias) % (2*PI) if touch else key
        ticks = cadence.get(c.f, 2) if cadence else 2
        following = advance(p, command, table, ticks) if ticks else p
        score += loss(p, following, cues[j-1].pin if j else None, c.pin, scale)
        poses.append(following)
        commands.append(command)
        if exit_box and all(lo <= v <= hi for (lo, hi), v in
                            zip(exit_box, (following.x, height, following.z), strict=True)):
            # Movement after leaving the field is not a new input hypothesis.
            return Path(parent.start, bias, score, parent.poses+tuple(poses),
                        parent.commands+tuple(commands), c.f)
        p = following
    return Path(parent.start, bias, score, parent.poses+tuple(poses), parent.commands+tuple(commands))


def diverse(paths, limit, *, rank=lambda p: p.score):
    # Near-identical endings otherwise spend the entire beam on the last
    # unobserved key. This is ranking only: do not merge their field states.
    selected, rest, seen = [], [], set()
    for path in sorted(paths, key=rank):
        key = path.start, tuple((p.x//512, p.z//512) for p in path.poses[::32])
        if key in seen:
            rest.append(path)
        else:
            seen.add(key)
            selected.append(path)
            if len(selected) == limit:
                break
    return selected+rest[:limit-len(selected)]


def infer(cues, entry, scale, assets, *, biases, width=12, beam=64, exit_box=None, cadence=None,
          pad_preview=0):
    """Offline proposals. Bound paths, never AT bits. Return pruning stats."""
    if not 1 <= width <= beam or not cues or not biases:
        raise ValueError('empty domain or invalid beam')
    if any(a.f+1 != b.f for a, b in zip(cues, cues[1:])):
        raise ValueError('nonconsecutive pin samples')
    if pad_preview and (pad_preview < 0 or exit_box or any(c.angle is not None for c in cues)):
        raise ValueError('pad preview requires a pad-only clip without exit search')
    origin = Pose.entrance(entry)
    table = assets.sincos
    # A brief gesture can precede the first readable map. The first input
    # need not be touch; allow an earlier pad start in the visible prefix.
    first_ray = next((i for i, c in enumerate(cues) if c.angle is not None), len(cues))
    starts = range(min(len(cues), first_ray+6, 12))
    frontier = []
    completed = []
    pruned = expanded = 0
    for first, end, touch, defer in blocks(cues):
        candidates = []
        for i in starts:
            if first <= i < end:
                idle = sum(loss(origin, origin, cues[j-1].pin if j else None, cues[j].pin, scale)
                           for j in range(i))
                frontier.append(Path(cues[i].f, 0, idle, (origin,), ()))
        for parent in frontier:
            i = max(first, parent.start-cues[0].f)
            if touch:
                choices = ((b, None) for b in biases if not parent.commands
                           or cues[first-1].angle is None or abs(b-parent.bias) <= 64)
            else:
                choices = [(parent.bias, k) for k in (*assets.dpad, None)
                           if parent.commands or k is not None]
            for b, key in choices:
                child = extend(parent, cues, i, end, b, key, scale, table, exit_box, entry['raw'][1], cadence)
                expanded += 1
                if child.contact is None:
                    candidates.append(child)
                elif not any(c.pin is not None for c in cues[child.contact-cues[0].f+9:]):
                    completed.append(child)
        if pad_preview and end < len(cues):
            # With sparse pins the latch/turn can delay any visible motion
            # beyond this block. Rank using the same loss on a short hold;
            # keep only the original prefix, not the preview poses or cost.
            def preview(path):
                return extend(path, cues, end, min(end+pad_preview, len(cues)), path.bias,
                              path.commands[-1], scale, table, None, entry['raw'][1], cadence).score
            frontier = diverse(candidates, beam, rank=preview)
        else:
            frontier = candidates if defer else diverse(candidates, beam)
        pruned += len(candidates)-len(frontier)
    if exit_box:
        frontier = completed
    return diverse(frontier, width), dict(expanded=expanded, beam_dropped=pruned,
                                         output_dropped=max(0, len(frontier)-width))
