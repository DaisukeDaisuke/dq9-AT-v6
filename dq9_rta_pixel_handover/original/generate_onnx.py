"""Exact ONNX reconstruction from preserved protobuf graph templates and tensor bytes.

No ONNX model, ROM, training data, numerical solver, numpy or GPU is required.
The templates store graph topology, tensor metadata, and zero-length raw_data;
each removed raw_data tensor is independently content-addressed by SHA-256.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent


def sha(b):
    return hashlib.sha256(b).hexdigest()


def var(n):
    b = bytearray()
    while n >= 128:
        b.append((n & 127) | 128)
        n >>= 7
    b.append(n)
    return bytes(b)


def readvar(b, i):
    n = s = 0
    while i < len(b):
        v = b[i]; i += 1; n |= (v & 127) << s
        if v < 128:
            return n, i
        s += 7
    raise ValueError('truncated varint')


def fields(b):
    i = 0
    while i < len(b):
        start = i
        k, i = readvar(b, i)
        w = k & 7
        if w == 2:
            n, i = readvar(b, i)
            end = i + n; value = b[i:end]
        elif w == 0:
            value, end = readvar(b, i)
        elif w in (1, 5):
            end = i + (8 if w == 1 else 4); value = b[i:end]
        else:
            raise ValueError(f'Unsupported wire type {w}')
        if end > len(b): raise ValueError('truncated field')
        yield k >> 3, w, value, b[start:end]
        i = end


def field(k, b):
    return var(k * 8 + 2) + var(len(b)) + b


def transform(model, replace):
    # GraphProto.initializer -> TensorProto.raw_data; preserve all other bytes,
    # field ordering, graph nodes, attributes, opset, inputs, outputs.
    out = []
    index = 0
    for k, w, v, raw in fields(model):
        if k != 7 or w != 2:
            out.append(raw); continue
        graph = []
        for gk, gw, gv, gr in fields(v):
            if gk != 5 or gw != 2:
                graph.append(gr); continue
            fs = list(fields(gv))
            name = next((t.decode('utf-8') for a, _, t, _ in fs if a == 8), '')
            dims = [t for a, _, t, _ in fs if a == 1]
            dtype = next((t for a, _, t, _ in fs if a == 2), None)
            tensor = []
            for tk, tw, tv, tr in fs:
                if tk == 9 and tw == 2:
                    tensor.append(field(9, replace(index, name, dims, dtype, tv)))
                    index += 1
                else:
                    tensor.append(tr)
            graph.append(field(5, b''.join(tensor)))
        out.append(field(7, b''.join(graph)))
    return b''.join(out)


def create_snapshots(root, model_paths):
    bank = root/'fast_onnx'; (bank/'tensors').mkdir(parents=True, exist_ok=True)
    manifest = {}
    for rel in model_paths:
        path = root/rel; original = path.read_bytes(); records = []
        def strip(i, name, dims, dtype, data):
            digest = sha(data); dst = bank/'tensors'/digest
            if not dst.exists(): dst.write_bytes(data)
            records.append(dict(index=i, name=name, shape=dims, onnx_dtype=dtype,
                                bytes=len(data), sha256=digest))
            return b''
        template = transform(original, strip)
        key = rel.replace('/', '__')
        (bank/(key+'.graph')).write_bytes(template)
        manifest[rel] = dict(template=key+'.graph', template_sha256=sha(template),
                             bytes=len(original), sha256=sha(original), tensors=records)
    (bank/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2),encoding='utf-8')
    return manifest


def generate(root, dest, selected=None):
    bank = root/'fast_onnx'; manifest = json.loads((bank/'manifest.json').read_text(encoding='utf-8'))
    result = []
    for rel, meta in manifest.items():
        if selected and rel not in selected: continue
        t0 = time.perf_counter(); template = (bank/meta['template']).read_bytes()
        if sha(template) != meta['template_sha256']: raise ValueError('graph hash mismatch')
        def load(i, name, dims, dtype, empty):
            rec = meta['tensors'][i]
            if empty or (i,name,dims,dtype) != (rec['index'],rec['name'],rec['shape'],rec['onnx_dtype']):
                raise ValueError('tensor metadata mismatch')
            b = (bank/'tensors'/rec['sha256']).read_bytes()
            if len(b) != rec['bytes'] or sha(b) != rec['sha256']: raise ValueError('tensor hash mismatch')
            return b
        model = transform(template, load)
        if len(model) != meta['bytes'] or sha(model) != meta['sha256']:
            raise ValueError('reconstructed model does not match original')
        p = dest/rel; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(model)
        result.append(dict(path=rel, bytes=len(model), sha256=sha(model), seconds=time.perf_counter()-t0))
    if selected and len(result)!=len(set(selected)): raise ValueError('unknown model selection')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT/'generated')
    p.add_argument('--model', action='append', help='archive-relative model path; default all saved graphs')
    a = p.parse_args(); t0=time.perf_counter()
    print(json.dumps(dict(models=generate(ROOT,a.out,a.model), total_seconds=time.perf_counter()-t0),indent=2))