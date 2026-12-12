"""Package source, non-reproducible labels and exact calculated initializers only."""
from pathlib import Path
import hashlib, json, zipfile

ROOT=Path(__file__).resolve().parent
FOLDERS={'dq9_dynamic_teacher','dq9_dynamic_scale','dq9_lighting_nn','dq9_weight_diagnosis',
         'dq9_capacity','dq9_size_debug','dq9_roi_repair','dq9_two_onnx',
         'dq9_silhouette_probe','dq9_position_poc','dq9_98800_latest','dq9_195000_latest'}
SRC={'.py','.js','.cjs','.mjs','.md','.sh'}
# Keep manually authored supervision, fixed calibration/config, and metadata
# needed by the existing source. Do not ship old prediction/feature caches.
INPUTS={'labels.json','visual_grid.json','visual_tracks.json','new_labels.json','fresh_labels.json',
        'visual195000.json','step1_labels.json','extra_visual_training.json','scale_labels.json',
        'local_labels.json','rebuild_labels.json','species_ids.json','size_envelopes.json',
        'configuration.json','manifest.json','verified_models.json','species_adapter.json',
        'sequential_metrics.json','weight_changes.json','capture_manifest.json'}
ROOT_FILES={'README.md','generate_onnx.py','edit_tensor.py','prepare_latest_fit.py','pack_source.py',
            'restore_paths.py','restore_frames.py','restore_teachers.py','restore_backgrounds.py',
            'restore_fixture_frames.py','restore_project_inputs.py','verify_latest.py',
            'environment.json','requirements-inference.txt','requirements-rebuild.txt',
            'bank_inventory.json','atlas_inventory.json','fixture_hashes.json'}

def select(p):
    rel=p.relative_to(ROOT);parts=rel.parts
    if '__pycache__' in parts:return False
    if len(parts)==1:return p.name in ROOT_FILES
    if parts[0]=='verification':return p.suffix in ('.json','.txt')
    if parts[0]=='fast_onnx':return p.suffix=='.graph' or p.name=='manifest.json' or parts[1]=='tensors'
    if parts[:2]==('mnt','data') and len(parts)>3 and parts[2] in FOLDERS:
        return p.suffix in SRC or p.name in INPUTS or (parts[2]=='dq9_position_poc' and p.suffix=='.csv')
    if parts[0]=='tmp':return p.name=='capture.json' or (parts[1]=='dq9research' and p.suffix in SRC)
    return False

def main():
    import sys
    out=Path(sys.argv[1]);files=sorted(p for p in ROOT.rglob('*') if p.is_file() and select(p))
    records=[]
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            name=p.relative_to(ROOT).as_posix();data=p.read_bytes();h=hashlib.sha256(data).hexdigest()
            records.append((name,len(data),h));z.write(p,name)
        z.writestr('FILE_MANIFEST.tsv','path\tbytes\tsha256\n'+''.join(f'{n}\t{s}\t{h}\n' for n,s,h in records))
        z.writestr('SHA256SUMS',''.join(f'{h}  {n}\n' for n,s,h in records))
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,s,h in records)
    print(json.dumps(dict(path=str(out),files=len(records),bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),uncompressed=sum(s for n,s,h in records)),indent=2))

if __name__=='__main__':main()