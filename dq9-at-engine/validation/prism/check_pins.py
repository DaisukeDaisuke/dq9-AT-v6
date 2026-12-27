"""Check saved pin trajectories and withhold the same marker samples in two fits."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from player.map_cues import Cue
from player.pin_motion import Pose, advance, infer, interval, pixel
from rom.rom_assets import Assets


def verify(leg, entry, assets):
    for path in leg['paths']:
        state = Pose.entrance(entry)
        for command, point in zip(path['commands'], path['poses'], strict=True):
            state = advance(state, command, assets.sincos)
            if [state.x, state.z] != point:
                raise AssertionError('command replay differs')
    for cut in leg['cuts']:
        if 'retrospective' not in cut:
            continue
        support = 0
        for lane, mask in cut['retrospective'].items():
            if int(lane) not in cut['lanes'] or not int(mask, 16):
                raise AssertionError('bad lane projection')
            support |= int(mask, 16)
        if support.bit_count() > cut['count'] or (cut['values'] is not None and
                support & ~sum(1 << a for a in cut['values'])):
            raise AssertionError('feedback grew AT support')


def heldout(cues, entry, scale, assets, beam):
    # The decoder's f % 3 == 2 pin is withheld from both. In the second
    # fit the sequence also includes adjacent readings (0 -> 1).
    samples = [c for c in cues[20:-20] if c.f % 3 == 2 and c.pin]
    if not samples:
        raise ValueError('empty holdout')
    results = []
    for phases in ((0,), (0, 1)):
        masked = [c if c.f % 3 in phases else replace(c, pin=None, scroll=None) for c in cues]
        # No enemy, exit time or later field used to rank the best proposal.
        paths, _ = infer(masked, entry, scale, assets, biases=range(-128, 129, 32),
                         width=1, beam=beam)
        best = paths[0]
        exact = 0
        for sample in samples:
            pose = best.poses[sample.f-best.start+1]
            match = (pixel(pose.x, scale), pixel(pose.z, scale)) == sample.pin
            if match != all(lo <= x <= hi for x, (lo, hi) in zip((pose.x, pose.z),
                            (interval(p, scale) for p in sample.pin), strict=True)):
                raise AssertionError('pixel inverse differs')
            exact += match
        results.append(exact)
    return len(samples), *results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rom', type=Path)
    p.add_argument('reports', type=Path, nargs='+')
    args = p.parse_args()
    assets = Assets(args.rom)
    for file in args.reports:
        data = json.loads(file.read_text())
        for name, source in [('F05', 'M03'), ('F06', 'F05')]:
            if name not in data:
                continue
            leg = data[name]
            entry, = (e for e in assets.entries[name] if e['source'] == source)
            verify(leg, entry, assets)
            cues = [Cue(c['f'], tuple(c['pin']) if c['pin'] else None, c['scroll'], c['angle'])
                    for c in leg['cues']]
            print(data['video'], name, 'n, sparse, adjacent:',
                  heldout(cues, entry, assets.configs[name]['scale'], assets, data['beam']))


if __name__ == '__main__':
    main()
