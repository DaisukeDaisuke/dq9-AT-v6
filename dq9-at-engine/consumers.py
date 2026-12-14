"""AT boundary evidence and the first normal pickup revisit (chapters 36, 41–44)."""
from dataclasses import dataclass
from pathlib import Path
from struct import pack, unpack


def entry_floor(evidence):
    """Sum independent lower bounds only for disjoint, documented episodes.

    An episode begins with a verified empty field. Counts refer to distinct
    ordinary births, never template hits. Resetting the RNG starts a new ledger.
    """
    last = -1
    total = evidence['lower']
    if total < 0:
        raise ValueError('negative bound')
    for e in evidence['episodes']:
        if e['origin'] != evidence['origin'] or not e['reason']:
            raise ValueError('missing evidence or changed AT origin')
        if not last <= e['start'] < e['end']:
            raise ValueError('overlapping evidence')
        last = e['end']
        births = e.get('distinct_births',0)
        if births and not e.get('empty_start'):
            raise ValueError('cannot count carried actors as new births')
        extra = e.get('other_required',0)
        if min(births,extra) < 0:
            raise ValueError('negative consumption')
        total += births*2 + extra
    return total


def entry_draws(spec):
    """A total OR decomposed loaded containers and an independent remainder."""
    if isinstance(spec,list):
        result = spec
    else:
        if set(spec) != {'loaded_rank_sizes','other'} or min(spec['loaded_rank_sizes'],default=0)<0:
            raise ValueError('invalid map load evidence')
        known = sum(n>0 for n in spec['loaded_rank_sizes'])
        result = [known+d for d in spec['other']]
    if not result or any(type(n) is not int or n<0 for n in result):
        raise ValueError('missing map load draw domain')
    return sorted(set(result))


def ordinary_profiles(rom, spring):
    from rom.rom_assets import nitro,narc,script
    if spring not in range(8):
        raise ValueError('invalid spring group')
    b = Path(rom).read_bytes()
    archive = dict(narc(b[slice(*nitro(b)['data/scenario/flditem.pac'])]))
    bias = {v[0]:v[1+spring*3:4+spring*3] for op,v in script(archive['fldbias.bin']) if op==103}
    result = {}
    for i in range(1,64):
        name = f'F{i:02}flditem.bin'
        if name not in archive:
            continue
        for op,v in script(archive[name]):
            if op == 102 and v[0] < 98:
                if v[2] != 1:
                    raise ValueError('unhandled area flag')
                result[v[0]] = tuple(v[5:8] if v[4]==8 else bias[v[4]])
    return result


def f32(v):
    return unpack('<f',pack('<f',v))[0]


@dataclass
class Sweep:
    """One shared clock; call only when the field routine actually executes.

    sweep=0 is the initial pass. No pickups/reload. For a short late
    window specify its starting pass; don't cross two due visits per area.
    At a due revisit, unknown fullness gives {0,2}, not a free +1.
    """
    profiles: dict
    seconds: float = 60.
    index: int = 0
    sweep: int = 0
    window_start: int = 0

    def tick(self, effective_ms, *, full=None, special=None):
        if effective_ms < 0 or not 0 <= self.index < 100:
            raise ValueError('invalid pickup time or index')
        current = f32(self.seconds + f32(effective_ms/1000))
        if current < 60 and self.index == 0:
            self.seconds = current
            return (0,)
        i = self.index
        if not 0 <= self.window_start <= self.sweep or self.sweep > max(30,self.window_start+29):
            raise ValueError('later pickup history unresolved')
        if i >= 98 and self.sweep % 60:
            # 0208ea10 sets period 2*30. 0208ec78 decrements these two
            # counters even when full; no direct draw between due passes.
            draws = (0,)
        elif i >= 98:
            if special is None:
                raise ValueError('explicit special-slot draw alternatives required')
            draws = tuple(entry_draws(special))
        elif i not in self.profiles:
            draws = (0,)
        elif self.sweep == 0:
            draws = (2,)
        elif self.profiles[i][1] == self.profiles[i][2]:
            # The initial minimum already filled this slot (no collection).
            draws = (0,)
        elif self.sweep % self.profiles[i][0] == 0:
            draws = (0,2) if full is None else (0,) if full else (2,)
        else:
            draws = (0,)
        self.seconds = 0. if current >= 60 else current
        self.index = (i+1)%100
        if not self.index:
            self.sweep += 1
        return draws


def pickup_schedule(rom, spec):
    """Conditional times of draws in one clock hypothesis, never wall-clock minutes."""
    clock = Sweep(ordinary_profiles(rom,spec['spring']),**spec['initial'])
    events = []
    last = -1
    for row in spec['calls']:
        t = row['pts']
        if t <= last:
            raise ValueError('unordered pickup calls')
        last = t
        draws = clock.tick(row['effective_ms'], full=row.get('full'), special=row.get('special'))
        if draws != (0,):
            events.append((t,draws))
    return events


def between(events, start, end):
    """Totals of independent draw alternatives in (start,end]."""
    totals = {0}
    for t,draws in events:
        if start < t <= end:
            totals = {a+d for a in totals for d in draws}
    return tuple(sorted(totals))
