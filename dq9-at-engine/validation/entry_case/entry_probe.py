"""Offline v9 diagnosis for story-98800. Requires Python 3.10+. Never feed this to inference."""
import argparse
import json
import subprocess
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

def replay(job):
    a, z, shift = job
    delta = z - 2332
    name = f'{z}-{shift}' + ('-restore' if a.restore_at else '')
    with TemporaryDirectory(dir=a.out) as tmp:
        log = Path(tmp) / 'trace.jsonl'
        encounters = Path(tmp) / 'enc.jsonl'
        args = [a.exe, a.rom, a.dsm, '--seed', '194290', '--restore', a.dst,
                '--allow-crc-mismatch', '--trace', log, '--encounters', encounters]
        commands = ['render 1']
        for f in range(98800, a.end):
            if f == shift:
                commands.append(f'at-shift {delta & 0xffffffff}')
            if f == a.restore_at:
                commands.append(f'at-shift {(-delta) & 0xffffffff}')
            commands.extend(['step 1 "."' if f < a.pixels_until else 'step 1', 'actors'])
            if a.clock:
                commands.extend(['memory 0x020f378c 24','memory 0x02114af0 4','memory 0x020fdaac 13',
                                 'memory 0x022bbe58 4', 'memory 0x022bbebc 2'])
        proc = subprocess.run(args, input='\n'.join(commands + ['quit', '']), cwd=tmp,
                              capture_output=True, text=True, encoding='utf-8', check=True)
        rows = iter(json.loads(s) for s in proc.stdout.splitlines() if s.startswith('{'))
        start = next(rows)
        if (start['frame'], start['atDraws'], start['atResets']) != (98800, 2325, 0):
            raise RuntimeError('Unexpected DST')
        if not next(rows)['ok']:
            raise RuntimeError('Render failed')
        tape = [194290]
        states = []
        prev = None
        for f in range(98801, a.end+1):
            if f-1 in (shift,a.restore_at) and not next(rows)['ok']:
                raise RuntimeError('Shift failed')
            s, actors = next(rows), next(rows)
            if (s['frame'], s['renderedFrame'], actors['frame'], s['atResets']) != (f, f, f, 0):
                raise RuntimeError(f'Invalid frame {f}')
            at = s['atDraws'] + (delta if f > shift and (not a.restore_at or f <= a.restore_at) else 0)
            while len(tape) <= at:
                tape.append((tape[-1]*0x41c64e6d+0x3039) & 0xffffffff)
            if at < 0 or tape[at] != s['at']:
                raise RuntimeError('Invalid LCG state')
            enemies = [[m['slot'], m['species'], m['instance'], *m['xyzRaw']] for m in actors['monsters']]
            states.append(dict(f=f, at=at, draws=s['atDraws'], player=actors['playerRaw'],
                               map=actors['mapRaw'], enemies=enemies, lr=[], encounter=False))
            if a.clock:
                tm, loop, zone = next(rows), next(rows), next(rows)
                yaw, node = next(rows), next(rows)
                if any(q['frame'] != f for q in (tm,loop,zone,yaw,node)):
                    raise RuntimeError('Clock sample phase')
                eff, true, speed, anim, ticks, pending = struct.unpack('<IIiIII',bytes.fromhex(tm['hex']))
                zone_id, flags, timer, enabled = struct.unpack('<HH4xIB',bytes.fromhex(zone['hex']))
                states[-1].update(effective_ms=eff, true_ms=true, ticks=ticks, pending=pending,
                                  loop=int.from_bytes(bytes.fromhex(loop['hex']),'little'),
                                  zone0=zone_id, zone0_flags=flags, zone0_enabled=enabled,
                                  zone0_timer=timer)
                if actors['leaderPtr'] == 0x022bbe04:
                    states[-1].update(yaw=int.from_bytes(bytes.fromhex(yaw['hex']),'little',signed=True),
                                      node=int.from_bytes(bytes.fromhex(node['hex']),'little'))
            if f <= a.pixels_until:
                import hashlib
                rgb = (Path(tmp) / f'frame-{f:06d}.ppm').read_bytes().split(b'\n',3)[3]
                if len(rgb) != 256*384*3:
                    raise RuntimeError('Expected both screens')
                states[-1]['screens'] = [hashlib.sha256(part).hexdigest()
                                         for part in (rgb[:147456],rgb[147456:])]
                bottom = rgb[147456:]
                states[-1]['changed_pixels'] = (0 if prev is None or bottom == prev else
                    sum(bottom[j:j+3] != prev[j:j+3] for j in range(0,len(bottom),3)))
                prev = bottom
        if not next(rows)['stopped']:
            raise RuntimeError('Unexpected end')
        for line in log.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            if r['address'] == 0x020eee90 and r.get('lcg'):
                states[r['frame']-98800]['lr'].append(f"{r['lr']:08x}")
        previous = 2325
        for s in states:
            if s['draws']-previous != len(s['lr']):
                raise RuntimeError(f"Trace phase differs at {s['f']}")
            previous = s['draws']
        for line in encounters.read_text(encoding='utf-8').splitlines():
            states[json.loads(line)['frame']-98800]['encounter'] = True
        with (a.out / f'{name}.jsonl').open('x', encoding='utf-8') as out:
            for s in states:
                print(json.dumps(s, separators=(',', ':')), file=out)
        first = next((s['f'] for s in states if s['f']>98880 and s['lr']), None)
        return z, shift, states[79]['at'], first, states[-1]['at']

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('exe', 'rom', 'dsm', 'dst', 'out'):
        p.add_argument(name, type=lambda s: Path(s).resolve())
    p.add_argument('--zs', type=int, nargs='+', default=[1913,4792,2332,2331,1860])
    p.add_argument('--shifts', type=int, nargs='+', default=[98800,98880])
    p.add_argument('--end', type=int, default=99620)
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--pixels-until', type=int, default=0)
    p.add_argument('--clock', action='store_true', help='Include v9 JPN timing samples per validation/probe_lag.py.')
    p.add_argument('--restore-at', type=int, default=0,
                   help='Undo the initial shift after this frame, leaving prior effects intact.')
    a = p.parse_args()
    if not (98881 <= a.end <= 99830 and all(98800 <= f <= 98880 for f in a.shifts)):
        p.error('Invalid frame range')
    if a.restore_at and not max(a.shifts) < a.restore_at <= 98880:
        p.error('Invalid restore frame')
    a.out.mkdir(parents=True, exist_ok=True)
    tasks = [(a,z,f) for z in a.zs for f in a.shifts]
    print('Z shift AT_98880_before_late_shift first_draw_after_98880 AT_end')
    with ThreadPoolExecutor(a.jobs) as pool:
        for result in pool.map(replay, tasks):
            print(*result, flush=True)

if __name__ == '__main__':
    main()
