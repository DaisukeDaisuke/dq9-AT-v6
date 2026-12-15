"""Field reaction predicates. Only positive evidence may gate a history."""
from dataclasses import dataclass
from pathlib import Path
from struct import unpack_from

from player.node_domains import Q, distance_bounds


@dataclass(frozen=True)
class Behaviour:
    mode: int
    speed: int
    detection: int
    high: int
    low: int

    def notices(self, elapsed_ms, distance, forward=None, *, state=1, prohibited=False):
        if state not in (1,2) or elapsed_ms < 2000 or prohibited or self.detection not in (1,2,3,4):
            return False
        radius = (7 if self.detection in (1,3) else 15)*Q//2
        if self.detection in (3,4):
            return distance < radius
        if distance > radius:
            return False
        return None if forward is None else forward > 0xb50

    def reactions(self, high, elapsed_ms):
        """(state, draw count, parity or None), for eligible targets after discovery."""
        if elapsed_ms <= 225:
            return ((10,0,None),)
        choice = self.high if high else self.low
        fixed = (12,6,7) if high else (5,4)
        if choice < len(fixed):
            return ((fixed[choice],0,None),)
        if choice == len(fixed):
            return ((6,1,0),(7,1,1))
        raise ValueError('unknown reaction')


def load_behaviours(path):
    from rom.rom_assets import nitro
    rom = Path(path).read_bytes()
    return read_behaviours(rom[slice(*nitro(rom)['data/prm/fld_mons_data.bin'])])


def read_behaviours(b):
    pos, result = 16, {}
    while pos+4 <= len(b):
        tag, = unpack_from('<I',b,pos)
        if tag == 0xffffffff:
            break
        if tag & 65535 == 101:
            ident, word = unpack_from('<I8xI',b,pos+8)
            result[ident] = Behaviour(*((word >> k)&7 for k in (0,3,6,9,12)))
        pos += 4 + 4*b[pos+2]
    return result


def reachable(box, born, species, history, now, offset, height, rules):
    """Outer XZ bound for the low-strength chase branch, not proof of contact.

    Free floor, stationary until discovery, normal speed, no prior reaction.
    Unobserved turns/walls can shorten travel. No additional draw for state 4.
    """
    rule = rules.get(species)
    if not rule or rule.detection != 4 or rule.low != 1:
        return box
    dx,dz = offset
    for t,x,z in history:
        if now-t <= .225:
            break
        distance = distance_bounds(box,(x+dx,height,z+dz))[0]
        if rule.notices((t-born)*1000,distance):
            reach = int((now-t-.225)*60+1)*450
            return tuple((lo-reach,hi+reach) if i != 1 else (lo,hi)
                         for i,(lo,hi) in enumerate(box))
    return box
