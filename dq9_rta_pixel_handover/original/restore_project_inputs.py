"""Copy only the needed inputs from the existing Project attachments.

No ROM, DSM, DST or emulator binary is distributed with the source ZIP.
Run after extracting the ZIP. Original Project files remain unchanged.
"""
import argparse
import gzip
import hashlib
import json
import shutil
import tarfile
import zipfile
from pathlib import Path
from restore_paths import ROOT

EXPECTED = {
    'story.dsm': '30e26d5140346feb8325af8c0216a67f52fdf9b62b9ad44fc5e3d2abd3270059',
    'story-checkpoint.tar.gz': '51449e4bbef0e63b14ba3ff5a3b5770afad3f5238e40af28e242b001d212fc8b',
    'story-checkpoints-125000-200000-v8.tar.gz': 'dec72fb4d4bf7b8f2176ca8628c6aa61b16c5a53685a23eb4490595760dde4e9',
    'dq9-headless-v8-dst-movie.zip': '7e02e1c338e8d4cd704564acc77191d112afa9848104c406b175196a66050847',
    'dq9-headless-v9-dst-movie.zip': 'ca1d7c8081b0141ea9593e367ed17079c2a72dc023c069249e06840d82becc25',
    'dq9-code-prebuilt_v4-sandbox.tar.gz': 'ca22c66d5140710691a62e9e1a3cd300f877da1bf991d13f82eac4935d05d54d',
    'dq9_nds_4b219246.nds.gz.001': '5d2cd51e86d27c193c5430305c184be988497810e519c68336d291cac7b52614',
    'dq9_nds_4b219246.nds.gz.002': 'a20775deaacb40eba7c2bfaccd24788deb7e5a789170712c5c4478c584a5063c',
    'dq9_nds_4b219246.nds.gz.003': '71e707fe2c18c46d7fbffde95fcb8aa6a2c57d5a2662516da5ec2f9913e31a90',
}
ROM_SHA = 'b7a7f82f9da6f5bd08b5ae436d67cbde020f15e79534e0d34853201cd24d775d'

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def verified(project, name):
    p = project / name
    if sha(p) != EXPECTED[name]:
        raise ValueError(f'Project attachment SHA-256 mismatch: {p}')
    return p

def write(p, b, executable=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        if p.read_bytes() != b:
            raise ValueError(f'Refusing to overwrite different existing file: {p}')
    else:
        p.write_bytes(b)
    if executable:
        p.chmod(0o755)

def prepare_project(project, rom=None):
    project = Path(project).resolve()
    movie = verified(project, 'story.dsm')
    write(ROOT/'mnt/data/story.dsm', movie.read_bytes())
    # The original archive paths are retained deliberately for historical code.
    for version, rel in [(8, 'tmp/dq9research/emu'), (9, 'tmp/dq9v9')]:
        p = verified(project, f'dq9-headless-v{version}-dst-movie.zip')
        with zipfile.ZipFile(p) as z:
            name = 'desmume/movie-native/dq9-movie'
            write(ROOT/rel/name, z.read(name), executable=True)
    first = verified(project, 'story-checkpoint.tar.gz')
    later = verified(project, 'story-checkpoints-125000-200000-v8.tar.gz')
    with tarfile.open(first, 'r:gz') as t:
        for folder, frame in [('story-checkpoint-78000',78000),('story-checkpoint-98800-v7',98800)]:
            for ext in ('.dst','.dst.meta'):
                name = f'story-checkpoint/{folder}/story-{frame}{ext}'
                write(ROOT/'tmp/dq9research/states'/name,t.extractfile(name).read())
    with tarfile.open(later, 'r:gz') as t:
        for member in t:
            if not member.isfile() or not member.name.startswith('story-checkpoints-v8/'):
                continue
            if not member.name.endswith(('.dst','.dst.meta')) or '/' in member.name.split('/',1)[1]:
                continue
            b=t.extractfile(member).read()
            write(ROOT/'tmp/dq9capstates'/member.name,b)
            write(ROOT/'tmp/dq9newstates'/member.name,b)
            if member.name.startswith('story-checkpoints-v8/story-185000.'):
                write(ROOT/'tmp/dq9research/states'/member.name,b)
    if rom is None:
        target=ROOT/'project_inputs/game.nds';target.parent.mkdir(exist_ok=True)
        if not target.exists():
            joined=target.with_suffix('.nds.gz')
            if joined.exists():raise FileExistsError(joined)
            with joined.open('wb') as out:
                for i in (1,2,3):
                    with verified(project,f'dq9_nds_4b219246.nds.gz.{i:03}').open('rb') as f:shutil.copyfileobj(f,out)
            with gzip.open(joined,'rb') as f,target.open('wb') as out:shutil.copyfileobj(f,out)
            joined.unlink()
        rom=target
    rom=Path(rom).resolve()
    if sha(rom)!=ROM_SHA:raise ValueError('ROM SHA-256 mismatch')
    print(json.dumps({'rom':str(rom),'movie':str(ROOT/'mnt/data/story.dsm'),'project':str(project),'rom_sha256':ROM_SHA},indent=2))
    return rom

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=Path,required=True)
    p.add_argument('--rom',type=Path)
    a=p.parse_args();prepare_project(a.project_dir,a.rom)