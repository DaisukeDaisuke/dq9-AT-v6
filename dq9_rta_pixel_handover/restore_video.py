"""Restore the exact historical working video from the two supplied volumes.
The supplied volumes are truncated; missing bytes must be supplied externally.
Do not concatenate truncated volumes blindly.
"""
import argparse, hashlib, json, pathlib, shutil
P = pathlib.Path(__file__).resolve().parent

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--project-dir", type=pathlib.Path, required=True)
    a.add_argument("--gap-dir", type=pathlib.Path, required=True,
                   help="External directory with video_gap_1.bin and video_gap_2.bin (not shipped)")
    a.add_argument("--out", type=pathlib.Path, required=True)
    args = a.parse_args()
    m = json.loads((P/"recovery/video_manifest.json").read_text(encoding="utf-8"))
    vols = [args.project_dir/n for n in m["volumes"]]
    for p in vols:
        rec = m["volumes"][p.name]
        if p.stat().st_size != rec["size"] or digest(p) != rec["sha256"]:
            raise ValueError(f"Different volume: {p}; use the documented full-source procedure instead")
    for name in ("video_gap_1.bin", "video_gap_2.bin"):
        if not (args.gap_dir/name).is_file():
            raise FileNotFoundError(f"External video gap required: {args.gap_dir/name}")
    if args.out.exists():
        raise FileExistsError(args.out)
    tmp = args.out.with_name(args.out.name+".partial")
    with tmp.open("xb") as out:
        for path, skip in [(vols[0],512),(args.gap_dir/"video_gap_1.bin",0),
                           (vols[1],0),(args.gap_dir/"video_gap_2.bin",0)]:
            with path.open("rb") as f:
                f.seek(skip)
                shutil.copyfileobj(f,out)
    if tmp.stat().st_size != m["source_used_size"] or digest(tmp) != m["source_used_sha256"]:
        raise RuntimeError(f"Restored video differs: {tmp}")
    tmp.rename(args.out)
    print("Historical working video restored exactly:", args.out)

if __name__ == "__main__":
    main()