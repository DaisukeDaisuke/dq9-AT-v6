"""Bound new-game pickup opportunities in effective milliseconds (chapter 68).

No video timestamps, AT values or per-area quantity estimates enter this test.
Bounds are inclusive. A possible opportunity is NOT evidence of a draw.
"""
from dataclasses import dataclass
import json


MAX_STEP_MS = 50  # normal speed or slower
# Extremal integer-ms totals between float32 resets (DP in test_pickup_timer).
MIN_CYCLE_MS, MAX_CYCLE_MS = 59979, 60075


def attach_timer(config, path):
    if 'clocked' not in config:
        raise ValueError('pickup timer requires a clocked approach scenario')
    spec = config['clocked']['sweep']
    if 'timer' in spec or 'phases' in spec:
        raise ValueError('provide one pickup clock, not multiple timers or phases')
    timer = json.loads(path.read_text(encoding='utf-8'))
    timer_parameters(timer)
    spec['timer'] = timer


def bounds(pair):
    if (not isinstance(pair,(list,tuple)) or len(pair)!=2 or
            any(type(n) is not int for n in pair) or not 0<=pair[0]<=pair[1]):
        raise ValueError('expected ordered nonnegative integer millisecond bounds')
    return tuple(pair)


def effective_bounds(timer):
    if not isinstance(timer,dict) or timer.get('history')!='new_game_no_pickups_or_reload':
        raise ValueError('expected uninterrupted new-game pickup history')
    fields = timer.keys() - {'history','untracked_ms','max_calls'}
    if fields == {'effective_ms'}:
        return bounds(timer['effective_ms'])
    if fields == {'elapsed_ms','loss_ms'}:
        lo,hi = bounds(timer['elapsed_ms'])
        least,most = bounds(timer['loss_ms'])
        return bounds((max(0,lo-most),hi-least))
    raise ValueError('provide effective_ms or both elapsed_ms and loss_ms')


def timer_parameters(timer):
    lo,hi = effective_bounds(timer)
    reserve = timer.get('untracked_ms')
    cap = timer.get('max_calls')
    if type(reserve) is not int or reserve<0:
        raise ValueError('bound untracked effective time, including map gaps, in untracked_ms')
    if 'max_calls' in timer and (type(cap) is not int or cap*MAX_STEP_MS<lo):
        raise ValueError('invalid total pickup call bound')
    return lo,hi,reserve,cap


@dataclass(frozen=True)
class QuietWindow:
    start_ms: tuple          # external bounds just before the first modeled update
    untracked_ms: int        # reserve for all unmodeled calls, including transitions
    quiet_ms: tuple          # closed component of the complement of possible visits

    @property
    def safe_for_ms(self):
        return self.quiet_ms[1] - self.start_ms[1] - self.untracked_ms


def quiet_window(profiles, timer):
    """Find the no-draw interval containing the external clock, or return None.

    On each nonzero call the two float32 roundings cost < 2 microseconds.
    Zero-ms calls add exactly zero. For T integer ms there are at most T
    positive calls, optionally also bounded by max_calls for the entire run.
    At reset s: 60000*s - error <= T <= 60050*s + error (no carry).
    Slot i follows within another i*50 ms, NOT i*50 per reset.
    """
    lo,hi,reserve,cap = timer_parameters(timer)
    if not profiles:
        raise ValueError('missing ordinary pickup profiles')
    # Special 98/99 have their own 60-pass cycle. Sweep zero includes
    # even the areas guaranteed to be full after their initial visit.
    last = {60:99}
    for i,(period,minimum,capacity) in profiles.items():
        if not 1<=i<98 or period<=0 or not 0<=minimum<=capacity:
            raise ValueError('invalid ordinary pickup profile')
        if minimum<capacity:
            last[period] = max(last.get(period,0),i)

    # Only the preceding and following multiples of each ROM period can
    # delimit the quiet component. No iteration over the entire playthrough.
    error = (lo if cap is None else min(lo,cap))//500
    latest = min((lo+error)//60000, lo//MIN_CYCLE_MS)
    left,right = 0,None
    for period,index in last.items():
        prev = latest//period*period
        late = prev*(60000+MAX_STEP_MS)
        early = (prev+period)*60000
        # Solve T <= late + T/500 and T >= early - T/500 in integers.
        # Intersect the total rounding budget with independent per-cycle bounds.
        end = min(late*500//499, prev*MAX_CYCLE_MS)
        begin = max((early*500+500)//501, (prev+period)*MIN_CYCLE_MS)
        if cap is not None:
            end = min(end,late+cap//500)
            begin = max(begin,early-cap//500)
        left = max(left,end+index*MAX_STEP_MS+1)
        right = begin-1 if right is None else min(right,begin-1)
    if lo<left or hi+reserve>right:
        return None
    return QuietWindow((lo,hi),reserve,(left,right))


if __name__=='__main__':
    import argparse
    from dataclasses import asdict
    from pathlib import Path
    from consumers import ordinary_profiles

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rom',type=Path)
    parser.add_argument('timer',type=Path)
    parser.add_argument('--spring',type=int,default=0,choices=range(8))
    args = parser.parse_args()
    timer = json.loads(args.timer.read_text(encoding='utf-8'))
    window = quiet_window(ordinary_profiles(args.rom,args.spring),timer)
    if window is None:
        print(json.dumps(dict(status='pickup_clock_unresolved',start_ms=effective_bounds(timer))))
    else:
        print(json.dumps(dict(status='excluded',**asdict(window),safe_for_ms=window.safe_for_ms)))
