"""Read-only Git tree and payload check (Windows + Linux, no ROM required)."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

DEVICE = re.compile(r"^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³])$", re.I)
INVALID = re.compile(r'[<>:"\\|?*\x00-\x1f]')
MANIFEST = re.compile(r"([0-9a-fA-F]{64}) [ *](.+)")


def path_errors(paths):
    """Check all path prefixes, not just whole paths (directory collisions too)."""
    seen = {}
    kinds = {}
    errors = set()
    for path in sorted(set(paths)):
        parts = path.split("/")
        for i, part in enumerate(parts):
            name = "/".join(parts[:i+1])
            key = unicodedata.normalize("NFC", name).casefold()
            old = seen.setdefault(key, name)
            if old != name:
                errors.add(f"case/Unicode collision: {old!r} vs {name!r}")
            kind = "file" if i == len(parts)-1 else "directory"
            old_kind = kinds.setdefault(key, kind)
            if old_kind != kind:
                errors.add(f"file/directory collision: {name!r}")
            base = part.split(".", 1)[0].rstrip(" ")
            if (not part or part in (".", "..") or part.casefold() == ".git"
                    or part.endswith((" ", ".")) or INVALID.search(part)
                    or DEVICE.fullmatch(base)):
                errors.add(f"Windows-incompatible component: {name!r}")
            if len(part.encode("utf-16-le")) // 2 > 255:
                errors.add(f"component exceeds 255 UTF-16 code units: {name!r}")
    return sorted(errors)


def manifest_errors(manifest):
    errors = []
    seen = set()
    n = 0
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        match = MANIFEST.fullmatch(line)
        if not match:
            errors.append(f"{manifest}:{line_number}: invalid manifest entry")
            continue
        expected, rel = match.groups()
        if path_errors([rel]) or rel.startswith("/") or rel in seen:
            errors.append(f"{manifest}:{line_number}: unsafe or duplicate path {rel!r}")
            continue
        seen.add(rel)
        p = manifest.parent.joinpath(*rel.split("/"))
        n += 1
        if not p.is_file():
            errors.append(f"missing payload: {p}")
            continue
        with p.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected.lower():
            errors.append(f"SHA256 mismatch: {p}")
    errors.extend(path_errors(seen))
    return n, errors


def tracked_paths(root):
    data = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"])
    return [p.decode("utf-8", errors="strict") for p in data.split(b"\0") if p]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--paths-only", action="store_true")
    args = ap.parse_args()
    root = args.root.resolve()
    paths = tracked_paths(root)
    errors = path_errors(paths)
    print(f"Tracked paths: {len(paths)}")
    if not args.paths_only:
        # Check preserved payloads, not model manifests for generated outputs.
        for name in ("dq9_rta_pixel_handover/SHA256SUMS",
                     "dq9_rta_pixel_handover/original/SHA256SUMS"):
            p = root / name
            if not p.is_file():
                errors.append(f"missing manifest: {name}")
                continue
            n, bad = manifest_errors(p)
            errors.extend(bad)
            print(f"{name}: {n} entries; {len(bad)} errors")
    for err in errors:
        print(err, file=sys.stderr)
    if errors:
        return 1
    print("Portability and requested payload checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())