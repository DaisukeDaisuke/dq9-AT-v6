"""Restore released ONNX files from original saved graph/tensors and patches.
No ROM, video, training, or changes to historical builders.
"""
import hashlib, json, pathlib, subprocess, sys
import numpy as np

P = pathlib.Path(__file__).resolve().parent
def main():
    import os
    os.chdir(P)
    subprocess.run([sys.executable, "original/generate_onnx.py", "--out", "generated"], check=True)
    from baseline import K, R
    from refine_roi import edit
    base = P/"generated/mnt/data/dq9_roi_repair"
    names = {"refined.onnx":"repaired_fused.onnx",
             "refined_raw_teacher.onnx":"repaired_raw_teacher.onnx",
             "refined_detector.onnx":"scale_complete_residual_detector.onnx"}
    with np.load(R/"head_patch.npz", allow_pickle=False) as bank:
        changes = dict(bank)
    for dest, src in names.items():
        edit(base/src, R/dest, changes, K)
    with np.load(P/"patch.npz", allow_pickle=False) as bank:
        changes = dict(bank)
    for dest in names:
        edit(R/dest, P/("rta_"+dest), changes, K)
    subprocess.run([sys.executable, "build_open.py"], check=True)
    expected = json.loads((P/"MODEL_SHA256.json").read_text(encoding="utf-8"))
    for name, digest in expected.items():
        actual = hashlib.sha256((P/name).read_bytes()).hexdigest()
        if actual != digest:
            raise RuntimeError(f"SHA256 mismatch {name}: {actual} != {digest}")
    print(f"Released models: {len(expected)}/{len(expected)} SHA256 match")

if __name__ == "__main__":
    main()