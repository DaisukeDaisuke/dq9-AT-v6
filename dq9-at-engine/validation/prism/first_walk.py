"""First passages: recover an off-centre touch ray; identify actual map entries.

No input log, monster labels, seed, AT, or camera state. Frames are 30 Hz
capture indices relative to the cut, not game updates or elapsed true ms.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from field import Unresolved
from live import Route
from player.approach import direction
from player.movement import TAU
from rom.rom_assets import Assets
from rta_node_input import register
from vision.titles import load_font
from .binding import Binding
from .confirm import Confirm
from .observer import Observer, dictionary
from .palettes import read_colours, tables
from .route_video import RIGHT_EDGE
from .run import DEV, train_frames


def ray(image):
    """Fit a blue shaft with a free intercept. Require support along its length."""
    b, g, r = cv.split(image[40:172, 62:194].astype(np.int16))
    y, x = np.where((b > 185) & (b-r > 110) & (g-r > 50) & (b-g > 23))
    xy = np.column_stack((x-66, y-66)).astype('f')
    xy = xy[(xy**2).sum(1) < 60**2]
    if len(xy) < 60:
        return None
    lines = cv.HoughLinesPointSet(xy[:, None], 6, 30, -22, 22, 3, 0, np.pi, np.pi/90)
    if lines is None:
        return None
    for _, offset, angle in lines.reshape(-1, 3):
        normal = np.array([np.cos(angle), np.sin(angle)])
        pts = xy[abs(xy @ normal-offset) < 4]
        if len(pts) < 60:
            continue
        centre = pts.mean(0)
        axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
        axis *= np.sign(centre @ axis)
        radius = pts @ axis
        # A blue wing far from the origin does not constitute a touch cue.
        if np.count_nonzero(np.histogram(radius, bins=np.arange(0, 51, 5))[0] >= 4) >= 8:
            return round(np.arctan2(*axis)*4096) % TAU
    return None


def decode(folder, key):
    video, = folder.glob('*'+key+'*.mp4')
    start = DEV[key]-24
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(start), '-threads', '2', '-i', str(video),
           '-t', '48', '-an', '-vf', 'crop=1920:720:0:0,scale=512:192:flags=area,fps=30',
           '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    return np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(48*30, 192, 512, 3)


@dataclass
class Sample:
    f: int
    angle: int | None
    old: int | None
    marker: tuple
    spots: list


def movement_samples(samples, short_touch):
    """Use only a contiguous short gesture immediately preceding the long ray.

    Retain the original anchor so comparisons end on the same video frame.
    """
    head = next((i for i, r in enumerate(samples) if r.angle is not None), None)
    if head is None or any(r.spots for r in samples[:head]):
        raise Unresolved('missing_first_ray')
    begin = head
    if short_touch:
        while begin and samples[begin-1].old is not None:
            begin -= 1
    prefix = [replace(r, angle=r.old) for r in samples[begin:head]]
    return prefix + samples[head:], samples[head].f


def measure(reader, frames, db, lut, *, read_player=True, selected=('F05', 'F06')):
    """Use title and map geometry together; never use a later sight early."""
    fields = {key: [] for key in selected}
    active = None
    previous = None
    transitions = []
    for f, frame in enumerate(frames):
        top, bottom = frame[:, :256], frame[:, 256:]
        if f % 3 == 0:
            key, _ = reader.locate(top, bottom, right_edge=RIGHT_EDGE)
            if reader.title and 'M03' in reader.title['keys']:
                key = 'M03'
            if key == 'dark':
                active = None
            elif key and key != previous:
                transitions.append((key, f))
                previous = key
                active = None
                if key == 'D04':
                    break
                if key in fields:
                    if fields[key]:
                        raise ValueError('unexpected field re-entry')
                    active = key
                    obs = Observer('E' if key == 'F05' else 'W', db, lut)
                    confirm, bind = Confirm(), Binding()
        if not active:
            continue
        marker, spots = (), []
        if f % 3 == 0:
            reg = register(top, reader.maps[active]) if read_player else None
            if reg and reg['markers']:
                dx, dz = reg['shift']
                marker = tuple((x-dx, z-dz) for x, z, _ in reg['markers'])
            row = bind.step(confirm.step(bottom, obs.step(f, bottom)))
            spots = [s for s in row['spots'] if s['bound']]
        angle, old = (ray(bottom), direction(bottom)) if read_player else (None, None)
        fields[active].append(Sample(f, angle, old, marker, spots))
    return transitions, fields


class Survey:
    def __init__(self, rom, enc, dev):
        self.assets = Assets(rom)
        self.font = load_font(rom)
        self.reader = Route(self.assets, self.font)
        self.db = tables(enc)
        self.colours = read_colours(rom, set().union(*self.db.values()))
        self.dev = Path(dev)

    def read(self, key, frames, *, read_player=True, selected=('F05', 'F06')):
        keys = tuple(k for k in DEV if k != key)
        lut = dictionary(self.colours, train_frames(self.dev, keys))
        return measure(self.reader, frames, self.db, lut, read_player=read_player, selected=selected)
