"""Conditional solo-console party motion for the PRISM trajectory lanes.

JPN 020391ac: ordinary, alive, linked members, no scripted movement,
teleport, jump or collision. Assume the party starts together at a warp.
The leader is always the existing pin trajectory; no RAM positions or DSM
inputs are used. A follower's trail belongs to that specific lane.
"""

from collections import deque
from dataclasses import replace

from field import length, unit
from .pin_motion import Pose, SPEED, advance


def distance(a, b):
    return length((a.x - b.x, 0, a.z - b.z))


class Follower:
    def __init__(self, entry):
        self.pose = Pose.entrance(entry)
        self.trail = deque()
        self.limit = SPEED

    def step(self, ahead, motion, ticks):
        # Integrate with the latched target and old speed, then issue the
        # next order. The source is the preceding member, not always slot 0.
        p = advance(self.pose, None, motion.table, ticks, speed_limit=self.limit)
        if not self.trail and (ahead.x, ahead.z) == (p.x, p.z):
            self.pose = p
            return
        if not self.trail:
            self.trail.append(ahead)
        if distance(ahead, self.trail[-1]) > 0x800:
            self.trail.append(ahead)
            if len(self.trail) == 17:  # 16-slot write cursor caught the read cursor
                self.trail = deque([ahead])
        pending = len(self.trail) - 1
        self.limit = 0x24D if pending > 2 else 0x9D if pending <= 1 else SPEED
        if pending or distance(ahead, p) > 0x800 + 0xB33:
            target = self.trail[0]
            dx, _, dz = unit((target.x - p.x, 0, target.z - p.z))
            yaw = motion.bearing(dx, dz)
            p = replace(p, target=yaw, running=True)
            if pending and distance(target, p) <= 0x800:
                self.trail.popleft()
        self.pose = p


class Formation:
    def __init__(self, entry, size, motion):
        if not 1 <= size <= 4:
            raise ValueError("invalid party size")
        self.motion = motion
        self.height = entry["raw"][1]
        self.line = [Follower(entry) for _ in range(size - 1)]

    def positions(self):
        return tuple((a.pose.x, self.height, a.pose.z) for a in self.line)

    def step(self, leader, ticks=2):
        for member in self.line:
            member.step(leader, self.motion, ticks)
            leader = member.pose

    def attach(self, tick, leader):
        if not self.line:
            return tick
        if tick.before is None or tick.party or tick.before.party:
            raise ValueError("expected a leader-only tick with a generation pose")
        before = replace(tick.before, party=self.positions())
        self.step(leader, tick.ticks)
        return replace(tick, before=before, party=self.positions())
