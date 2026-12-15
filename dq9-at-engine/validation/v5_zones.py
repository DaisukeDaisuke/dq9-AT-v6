"""v9 oracle only: locate JPN zones in story_v5, independent of RTA timing.

Stock v9 supports the checkpoint census. For every DSM frame use the
observational build from validation.build_zone_trace and --replay.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from rom.rom_assets import nitro, script


def maps(rom):
    b = rom.read_bytes()
    return {v[0]: (v[4], v[2]) for op, v in script(b[slice(*nitro(b)['data/map/maplist9.bin'])])
            if op == 103 and v[0]}


def records(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def check(state, ref, start):
    for key in ('frame', 'at', 'btLow', 'btHigh', 'atResets', 'btResets', 'partialAfterSeed'):
        if state[key] != ref[key]:
            raise ValueError(f'{ref["frame"]}: replay mismatch: {key}')
    for key in ('atDraws', 'btDraws'):
        if state[key]-start[key] != ref[key+'FromV5Start']-start[key+'FromV5Start']:
            raise ValueError(f'{ref["frame"]}: counter mismatch: {key}')


def scan(args, start, end):
    dst = args.archive/start['archiveFile']
    if hashlib.sha256(dst.read_bytes()).hexdigest() != start['sha256']:
        raise ValueError(f'checkpoint digest mismatch: {dst}')
    first = start['frame']
    root = args.out/f'{first:06d}'
    root.mkdir(parents=True, exist_ok=True)
    cmd = [args.exe, args.rom, args.archive/'movie/v5.dsm', '--restore', dst]
    commands = ['memory 0x020f37d0 2']
    if args.replay and end:
        cmd += ['--samples', 'samples.jsonl', '--trace', 'rng.jsonl', '--encounters', 'calls.jsonl']
        commands += ['render 0', 'sample-every 1']
        commands += [f'step {min(600, end["frame"]-i)}' for i in range(first, end['frame'], 600)]
    with (root/'v9.log').open('w') as log:
        proc = subprocess.run(cmd, input='\n'.join(commands+['quit', '']), cwd=root,
                              text=True, stdout=subprocess.PIPE, stderr=log, check=True)
    replies = [json.loads(s) for s in proc.stdout.splitlines() if s.startswith('{')]
    if len(replies) != len(commands)+2 or not all(r['ok'] for r in replies):
        raise RuntimeError(replies)
    check(replies[0], start, start)
    zone = int.from_bytes(bytes.fromhex(replies[1]['hex']), 'little')
    changes = [(first, zone, start['atDrawsFromV5Start'])]
    if args.replay and end:
        check(replies[-2], end, start)
        frame = first
        for row in records(root/'samples.jsonl'):
            state, actor = row['state'], row['actors']
            frame += 1
            if frame != state['frame'] or frame != actor['frame']:
                raise ValueError(f'missing frame {frame}')
            if 'zone' not in actor:
                raise ValueError('--replay requires build_zone_trace')
            if actor['zone'] != changes[-1][1]:
                draws = state['atDraws']-start['atDraws']+start['atDrawsFromV5Start']
                changes.append((frame, actor['zone'], draws))
        if frame != end['frame']:
            raise ValueError('truncated samples')
    return changes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('exe', 'rom', 'archive', 'out'):
        p.add_argument(key, type=lambda s: Path(s).resolve())
    p.add_argument('--replay', action='store_true')
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    refs = sorted(records(args.archive/'verification.jsonl'), key=lambda r: r['frame'])
    if (refs[0]['frame'] != 0 or refs[-1]['frame'] != refs[0]['movieRecords'] or
            any(r['storyFrame'] != r['frame']+260001 for r in refs)):
        raise ValueError('unexpected v5 extent or frame origin')
    lookup = maps(args.rom)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['dsm', 'story', 'zone', 'key', 'name', 'drawsFromV5Start'])
    last = None
    with ThreadPoolExecutor(args.workers) as pool:
        for changes in pool.map(lambda a, b: scan(args, a, b), refs, refs[1:]+[None]):
            for frame, zone, draws in changes:
                if args.replay and zone == last:
                    continue
                writer.writerow([frame, frame+260001, zone, *lookup.get(zone, ('?', '?')), draws])
                last = zone
            sys.stdout.flush()


if __name__ == '__main__':
    main()
