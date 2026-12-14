"""Can any independent total shift rescue the chapter 45 four-control test?

Sensitivity only. Never estimates the real gap or supplies a live control.
"""
import argparse
import json
from pathlib import Path

from run import resources, union, warp_traces
from shrine import Tape, first_spawn


def check(rom, config, last, search):
    # Use the actual conditional set, not either witness or a flat interval.
    current = union(int(row['current_hex'],16) for row in last['reads'])
    if current.bit_count()!=last['count'] or last['seed']!=config['seed']:
        raise ValueError('inconsistent log or scenario')
    tape = Tape(config['seed'],config['entry_window'][1]+config['draw_budget'])
    nodes,(group,) = resources(rom,[7402])[7402]
    # Same first_spawn guard as live.arrival. This is just the allocated tape.
    limit = len(tape.raw)-current.bit_length()-2*search['updates']-1
    if limit<0:
        raise ValueError('draw budget')
    shifts = range(limit+1)
    entries = union(current << g for g in shifts)
    print('outdoor',current.bit_count(),'max_test_shift',limit,'union_entries',entries.bit_count())

    def best(hits):
        return max((current & (hits >> g)).bit_count() for g in shifts)

    masks = set()
    for name,trace in warp_traces(rom,search):
        trial = first_spawn(tape,entries,nodes,group,trace)
        if trial['unsupported'] or trial['pending']:
            raise ValueError('unresolved first births')
        births = trial['births']
        hits = union(1<<i for birth in births for i in birth['entries'])
        assert hits.bit_count()==trial['hits']
        masks.add(hits)
        print(name,'(ms,read offset)',sorted({(b['ms'],b['species_offset']) for b in births}),
              'max covered at a single shift',best(hits))
    print('distinct hit masks',len(masks),'max even with per-AT choice',best(union(masks)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('rom','scenario','records'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    plans = Path(__file__).resolve().parents[1]/'examples'/'conditional.json'
    with args.records.open() as f:
        outputs = [r['at'] for r in map(json.loads,f) if r['at']]
    if not outputs or outputs[-1]['status']!='conditional':
        raise ValueError('no resolved outdoor support')
    check(args.rom,json.loads(args.scenario.read_text()),outputs[-1],json.loads(plans.read_text())['warp_search'])
