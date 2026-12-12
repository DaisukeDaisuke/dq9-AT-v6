"""Recorded side-by-side DS screens -> ROM marker intervals and node DAG.

Capture samples are never expanded into artificial game frames. Capture FPS
is metadata, not a generator clock. The spatial envelopes are hypotheses.
"""
import argparse
import base64
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess


def register(top, reference):
    """Compression-tolerant ROM registration and dark marker proposals (BGR)."""
    import cv2
    import numpy as np
    roi = top[18:170, 10:245]
    if reference.shape[0] < roi.shape[0] or reference.shape[1] < roi.shape[1]:
        return None
    _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(reference, roi, cv2.TM_CCOEFF_NORMED))
    dx, dy = 10 - loc[0], 18 - loc[1]
    if not math.isfinite(score) or score < .75:
        return None
    aligned = cv2.warpAffine(reference, np.float32([[1, 0, dx], [0, 1, dy]]), (256, 192))
    delta = (aligned.astype('int16') - top.astype('int16')).mean(2)
    mask = ((top.max(2) < 90) & (delta > 50)).astype('uint8')
    mask[:18] = mask[170:] = 0
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    markers = [(float(x), float(y), int(s[4])) for s, (x, y) in zip(stats[1:], centers[1:])
               if 3 <= s[4] <= 35 and 2 <= s[2] <= 9 and 2 <= s[3] <= 9]
    return dict(score=score, shift=[dx, dy], markers=markers)


def marker_box(result, origin, scale, radius, height):
    """Hull of marker hypotheses, using the existing Q12 quantizer inverse."""
    from player.movement import bounds
    if not result or not result['markers']:
        raise ValueError('UNRESOLVED_POSITION: missing ROM registration or marker')
    dx, dy = result['shift']
    x = [p[0] - dx - origin[0] for p in result['markers']]
    z = [p[1] - dy - origin[1] for p in result['markers']]
    def interval(values):
        a, b = math.ceil(min(values) - radius), math.floor(max(values) + radius)
        if a > b:
            raise ValueError('UNRESOLVED_POSITION: marker interval contains no integer')
        return bounds(a, scale)[0], bounds(b, scale)[1]
    return interval(x), height, interval(z)


def resources(rom, map_key, path_member):
    """Reuse the project's ROM decoder; do not consume emulator assets."""
    from rom.rom_assets import nitro, script, obg
    import cv2
    b = Path(rom).read_bytes()
    fs = nitro(b)
    bridge = Path(__file__).resolve().parent / 'rom' / 'gp2_bridge.cjs'
    def get(name):
        a, z = fs[name]
        return b[a:z]
    def gp(name):
        return {k: base64.b64decode(v) for k, v in json.loads(subprocess.check_output(
            ['node', str(bridge)], input=get('data/pack_lv5/' + name + '.gp2')))}
    mini = gp('minimap')
    ops = list(script(mini[map_key + '.bmmp']))
    one = dict(ops)
    layers = {a[0]: a[1] for op, a in ops if op == 102}
    placements = [a for op, a in ops if op == 104]
    if len(placements) != 1 or one.get(109, [None])[0] == 4:
        raise ValueError('UNRESOLVED_MAP: not a single ordinary minimap layer')
    _, img, x, z = placements[0]
    off = one[100]
    scale = int(one[105][0] * 4096)
    if scale <= 0:
        raise ValueError('invalid ROM minimap scale')
    origin = [-8 * (off[0] + x), -8 * (off[1] + z)]
    reference = cv2.cvtColor(obg(mini[layers[img] + '.obg']), cv2.COLOR_RGB2BGR)
    return reference, origin, scale, gp('path')[path_member], get('data/prm/encfld.bin')


def read_capture(video, start, count):
    """Return real recorded samples in order; no fps resampling or duplicates."""
    import numpy as np
    raw = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=r_frame_rate,avg_frame_rate,width,height', '-of', 'json', str(video)]))
    stream = raw['streams'][0]
    if stream['width'] * 192 != stream['height'] * 512:
        raise ValueError('expected side-by-side two 4:3 DS screens without bars')
    fps = Fraction(stream['r_frame_rate'])
    if fps <= 0 or Fraction(stream['avg_frame_rate']) != fps:
        raise ValueError('UNRESOLVED_CAPTURE: use a constant-rate capture or a PTS adapter')
    data = subprocess.check_output(['ffmpeg', '-v', 'error', '-ss', str(start), '-i', str(video),
        '-map', '0:v:0', '-frames:v', str(count), '-vf', 'scale=512:192:flags=area',
        '-fps_mode', 'passthrough', '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-'])
    frames = np.frombuffer(data, dtype=np.uint8).reshape(-1, 192, 512, 3)
    if len(frames) != count:
        raise ValueError('UNRESOLVED_CAPTURE: short segment')
    return frames, float(fps)


def build_capture(video, rom, out, *, start, count, map_key, path_member,
                  radius, height, max_step, budget):
    from player.node_domains import read_nodes, build
    if not math.isfinite(radius) or radius < 0 or height[0] > height[1] or max_step < 0:
        raise ValueError('invalid spatial envelope')
    ref, origin, scale, graph, encounters = resources(rom, map_key, path_member)
    frames, fps = read_capture(video, start, count)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    path = out / 'path.bin'
    path.write_bytes(graph)
    (out / 'encfld.bin').write_bytes(encounters)
    nodes = read_nodes(path)
    rows = []
    for i, frame in enumerate(frames):
        r = register(frame[:, :256], ref)
        box = marker_box(r, origin, scale, radius, height)
        rows.append(dict(sample=i, t=start + i / fps, **r, box=box))
    layers = build(nodes, [r['box'] for r in rows], max_step, budget)
    result = dict(certified=False, source='recorded frames + ROM minimap',
                  map_key=map_key, capture_start=start, sample_fps=fps,
                  sample_time='nominal capture PTS, not game timer',
                  marker_radius=radius, height=height, max_step=max_step,
                  rows=rows, layers=layers, nodes=nodes)
    (out / 'positions.json').write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('video', 'rom', 'out'):
        p.add_argument(k, type=Path)
    p.add_argument('--start', type=float, required=True)
    p.add_argument('--count', type=int, required=True)
    p.add_argument('--map', required=True)
    p.add_argument('--path-member', required=True)
    p.add_argument('--marker-radius', type=float, default=1.5)
    p.add_argument('--height', type=int, nargs=2, required=True, metavar=('MIN_Q12', 'MAX_Q12'))
    p.add_argument('--max-step', type=int, required=True,
                   help='coarse Q12 displacement per recorded sample, not a timer')
    p.add_argument('--budget', type=int, default=200000)
    a = p.parse_args()
    if not math.isfinite(a.start) or a.start < 0 or a.count < 1:
        p.error('invalid capture segment')
    r = build_capture(a.video, a.rom, a.out, start=a.start, count=a.count, map_key=a.map,
                      path_member=a.path_member, radius=a.marker_radius, height=a.height,
                      max_step=a.max_step, budget=a.budget)
    print('samples', len(r['rows']), 'cells', sum(map(len, r['layers'])),
          'edges', sum(len(c['parents']) for l in r['layers'] for c in l))


if __name__ == '__main__':
    main()
