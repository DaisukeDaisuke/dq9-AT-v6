"""Materialize portable copies of historical scripts; originals stay untouched."""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent

def prepare(copy_all=False, work_dir=None, skip=()):
    # Work tree uses links for immutable inputs, copies for source files. All links
    # target this extracted package, never the previous environment.
    work = Path(work_dir).resolve() if work_dir is not None else ROOT / ('work-rebuild' if copy_all else 'work')
    for base in ('mnt/data', 'tmp'):
        source = ROOT / base
        for p in source.rglob('*'):
            if not p.is_file():
                continue
            if any(p.relative_to(ROOT).is_relative_to(Path(s)) for s in skip):
                continue
            dest = work / p.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() or dest.is_symlink():
                continue
            if p.suffix in ('.py', '.mjs', '.cjs', '.js', '.sh'):
                # UTF-8 only. Preserve the original file in the archive.
                s = p.read_text(encoding='utf-8')
                # Single-pass replacement: avoid rewriting a new absolute path.
                import re
                s = re.sub(r'/(?:mnt/data|tmp)(?=/)', lambda m: str(work)+m[0], s)
                dest.write_text(s, encoding='utf-8')
                shutil.copymode(p, dest)
            elif copy_all:
                shutil.copy2(p, dest)
            else:
                # Read-only source is preserved; scripts that create output files
                # should write to a fresh output location, not a linked artifact.
                dest.symlink_to(p)
    return work

if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--copy', action='store_true', help='independent writable work tree for full numerical rebuilds')
    print(prepare(p.parse_args().copy))