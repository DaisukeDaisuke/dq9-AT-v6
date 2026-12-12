"""Native screenshot adapter. This is the only player layer importing image libraries."""
import pathlib
import numpy as np
from PIL import Image
from .minimap_vision import arrow


def observations(assets, adapter, frames):
    adapter.last=None;prev=None;out=[]
    for a in frames:
        if a.shape != (384,256,3):
            raise ValueError('Expected native 256x384 RGB screenshots')
        bottom=a[192:];count=0 if prev is None else int(np.count_nonzero(np.any(bottom!=prev,axis=2)))
        out.append(dict(map=adapter.observe(a[:192]),arrow=arrow(bottom,assets.arrow_palette),changed=bool(count),changed_pixels=count,black=bool(np.max(a)<=4)));prev=bottom
    return out


def read_frames(path):
    files=sorted(pathlib.Path(path).glob('*.ppm'),key=lambda p:int(p.stem))
    if [int(p.stem) for p in files] != list(range(1,len(files)+1)) or not files:
        raise ValueError('Expected 1.ppm ... N.ppm without gaps')
    return (np.array(Image.open(p).convert('RGB')) for p in files)