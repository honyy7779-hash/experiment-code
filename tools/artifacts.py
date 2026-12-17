"""Pack or restore large research files without changing source files."""
import argparse
import hashlib
import json
import os
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "artifacts"
INDEX = STORE / "manifest.json"
BASE = Path("m1_m4/exp01_factorial")
FILES = [BASE / "data" / ("train_" + kind + ".pt") for kind in ("gmm", "uv")]
FILES += [BASE / "results" / group / "rewards.npyseq" for group in ("E00","E01","E10","E11")]
LIMIT = 32 * 1024 * 1024


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as data:
        for block in iter(lambda: data.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def pack(path):
    src = ROOT / path
    encoder = zlib.compressobj(6, zlib.DEFLATED, 31)
    buf = bytearray()
    parts = []
    with src.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            buf.extend(encoder.compress(block) if block else encoder.flush())
            while len(buf) >= LIMIT or (not block and buf):
                volume = STORE / (path.parent.name + "-" + path.name + ".gz.part-%03d" % len(parts))
                volume.write_bytes(buf[:LIMIT])
                del buf[:LIMIT]
                parts.append([volume.name,sha(volume)])
            if not block:
                break
    print("Packed", path, len(parts), flush=True)
    return dict(size=src.stat().st_size, sha256=sha(src), parts=parts)


def restore(path, entry, check_only):
    dest = ROOT / path
    if dest.is_symlink() or ROOT not in dest.resolve().parents:
        raise ValueError(path)
    exists = dest.exists()
    if exists and sha(dest) != entry['sha256']:
        raise RuntimeError("Local file differs, refusing to overwrite " + str(path))
    if check_only and not exists:
        raise FileNotFoundError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    decoder = zlib.decompressobj(31)
    h = hashlib.sha256()
    size = 0
    with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        for name, digest in entry["parts"]:
            vol = STORE / name
            if vol.parent != STORE or sha(vol) != digest:
                raise RuntimeError("Invalid volume " + name)
            with vol.open("rb") as data:
                for block in iter(lambda: data.read(65536), b''):
                    raw = decoder.decompress(block)
                    size += len(raw)
                    h.update(raw)
                    if not exists:
                        tmp.write(raw)
        if not decoder.eof or decoder.unused_data or size != entry['size'] or h.hexdigest() != entry['sha256']:
            raise RuntimeError("Invalid payload " + str(path))
        if not exists:
            tmp.flush()
            os.link(tmp.name,dest)
    print("Verified" if exists else "Restored",path,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("pack","restore","check"))
    action = parser.parse_args().action
    if action == "pack":
        STORE.mkdir(exist_ok=True)
        if INDEX.exists():
            parser.error("Archive already exists")
        records = {str(path):pack(path) for path in FILES}
        INDEX.write_text(json.dumps(records, indent=2) + "\n")
    else:
        records = json.loads(INDEX.read_text())
        if set(records) != set(map(str, FILES)):
            raise ValueError("Unexpected manifest paths")
        for path in FILES:
            restore(path, records[str(path)], action == "check")
