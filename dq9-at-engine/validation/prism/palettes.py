"""Read texel colour multisets (no geometry) from one checked JPN cartridge image.

Decoder deliberately limited to this enemy.gp2 and the selected field textures.
GP2 layout cross-checked against the supplied node-dq9-tools_v2/gp2.js.
"""
import hashlib
import json
from pathlib import Path
from struct import unpack_from

import numpy as np

ROM_SHA = 'b7a7f82f9da6f5bd08b5ae436d67cbde020f15e79534e0d34853201cd24d775d'
ENC_SHA = '4620030f0e33bfa91dc3edcd3cfa5eb357c469e2342da9d1fcf231d9ccd11756'
GROUPS = {'E': (16, 18, 19), 'W': (20, 21, 22, 23)}


def checked(path, digest):
    b = Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest() != digest:
        raise ValueError(f'Unexpected input version: {path}')
    return b


def tables(path):
    data = json.loads(checked(path, ENC_SHA))['main']
    out = {}
    for g in GROUPS['E'] + GROUPS['W']:
        row = data[str(g)]
        ids = []
        for item in row['data']:
            if len(ids) != item['start'] or item['end'] < item['start']:
                raise ValueError(f'Not contiguous: {g}')
            ids.extend([item['monsterId']] * (item['end'] - item['start'] + 1))
        if len(ids) != row['maxRand'] or int(row['id'], 16) != g:
            raise ValueError(f'Encounter row mismatch: {g}')
        out[g] = tuple(ids)
    return out


def half(b, pos):
    return unpack_from('<H', b, pos)[0]


def word(b, pos):
    return unpack_from('<I', b, pos)[0]


def inflate(data, size):
    it = iter(data)
    result = bytearray()
    while len(result) < size:
        flags = next(it)
        for bit in reversed(range(8)):
            if flags & (1 << bit):
                span = next(it)*256 + next(it)
                for _ in range(3 + (span >> 12)):
                    result.append(result[-1 - (span & 0xfff)])
            else:
                result.append(next(it))
            if len(result) >= size:
                break
    return bytes(result[:size])


def directory(g):
    count, header, names, data = unpack_from('<4H', g, 4)
    count &= 0xfff
    # File indices: 4-bit Huffman; filename pool: LZ. Data: uncompressed.
    pos = header * 4
    target = word(g, pos)
    tags = word(g, names*4)
    if (g[:4] != b'GPC2' or target % 8 != 2 or tags % 8 != 1
            or not word(g, 16) & 0x10000000):
        raise ValueError('Unsupported GP2 format')
    pos += 4
    tree = g[pos:pos + 2*(g[pos]+1)]
    pos += len(tree)
    node, nibbles = 1, []
    while len(nibbles) < (target >> 3)*2:
        packet = word(g, pos)
        pos += 4
        for i in reversed(range(32)):
            bit = (packet >> i) & 1
            code = tree[node]
            node = (node & ~1) + 2*(1 + (code & 63)) + bit
            if code & (128 >> bit):
                nibbles.append(tree[node])
                node = 1
    info = bytes(a + 16*b for a, b in zip(nibbles[::2], nibbles[1::2]))
    paths = inflate(g[names*4 + 4:data*4], tags >> 3).split(b'\0')
    entries = sorted((word(info, 12*i+4) & 0xffffff, word(info, 12*i+8) & 0xffffff)
                     for i in range(count))
    return {name.decode(): g[4*(data+o):4*(data+o)+size]
            for name, (o, size) in zip(paths, entries)}


def narc(b):
    if b[:4] != b'NARC':
        raise ValueError('Missing NARC')
    pos = 16 + word(b, 20)
    base = pos + word(b, pos + 4) + 8
    pos += 16
    files = {}
    for i in range(half(b, 24)):
        n = b[pos]
        name = b[pos+1:pos+1+n].decode()
        pos += n+1
        start, end = unpack_from('<II', b, 28+8*i)
        files[name] = b[base+start:base+end]
    return files


def lookup(b, pos):
    head = pos + half(b, pos+6)
    stride, offset = unpack_from('<HH', b, head)
    out = {}
    for i in range(b[pos+1]):
        p = head + offset + 16*i
        out[b[p:p+16].rstrip(b'\0').decode()] = head + 4 + i*stride
    return out


def texels(t):
    colours = []
    palettes = lookup(t, word(t, 52))
    for key, ptr in lookup(t, half(t, 14)).items():
        param = word(t, ptr)
        fmt = param >> 26 & 7
        w, h = 8 << (param >> 20 & 7), 8 << (param >> 23 & 7)
        off = word(t, 20) + (param & 65535)*8
        if fmt == 3:
            packed = np.frombuffer(t, np.uint8, w*h//2, off)
            idx = np.stack([packed & 15, packed >> 4], axis=1).ravel()
            if param & (1 << 29):
                idx = idx[idx != 0]
        elif fmt == 1:
            packed = np.frombuffer(t, np.uint8, w*h, off)
            idx = packed[packed >> 5 != 0] & 31
        else:
            raise ValueError(f'Unknown texture type: {fmt}')
        # Only these field models: pair by the 2-digit part suffix, not order.
        q, = [p for name, p in palettes.items() if name.endswith(key[-2:] + '_pl')]
        pal = np.frombuffer(t, '<u2', 16, word(t, 56) + 8*half(t, q))
        pixels = pal[idx]
        bgr = np.stack([(pixels >> shift) & 31 for shift in (10, 5, 0)], axis=1)
        colours.append(np.rint(bgr*255/31).astype(np.uint8))
    return np.concatenate(colours)


def read_colours(path, ids):
    rom = checked(path, ROM_SHA)
    archive = directory(rom[0xcf37e00:0xde54014])
    nat = 0xc7eac00
    n = word(rom, nat) & 4095
    pool = nat + 4 + n*20
    result = {}
    for i in range(n):
        stem, sid = unpack_from('<IH', rom, nat+8+20*i)
        if sid not in ids:
            continue
        name = rom[pool+stem:pool+stem+60].split(b'\0')[0].decode() + '_f'
        compressed = narc(archive[name+'.mon'])[name+'.cchr']
        if compressed[0] != 16:
            raise ValueError(name)
        inner = narc(inflate(compressed[4:], word(compressed, 0) >> 8))
        model = inner[name+'.nsbmd']
        result[sid] = texels(model[model.index(b'TEX0'):])
    if set(ids) != result.keys():
        raise ValueError('Missing field model')
    return result
