import shutil
from dataclasses import dataclass
from pathlib import Path

import libarchive

MAX_FILE = 400e6
MAX_TOTAL = 3e9
JUNK = ("__MACOSX", ".DS_Store")


@dataclass
class Extracted:
    files: int = 0
    bytes: int = 0
    skipped: int = 0


def extract(archive: Path, dest: Path) -> Extracted:
    root = dest.resolve()
    stats = Extracted()
    with libarchive.file_reader(str(archive)) as entries:
        for entry in entries:
            name = entry.pathname
            if name is None:
                stats.skipped += 1
                continue
            if isinstance(name, bytes):
                name = name.decode("cp437" if archive.suffix.lower() == ".zip" else "utf-8", "replace")
            name = name.replace("\\", "/")
            if entry.isdir or any(j in name for j in JUNK):
                continue
            target = (root / name).resolve()
            if not entry.isfile or not target.is_relative_to(root) or entry.size > MAX_FILE or stats.bytes > MAX_TOTAL:
                stats.skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "wb") as out:
                for block in entry.get_blocks():
                    out.write(block)
            stats.files += 1
            stats.bytes += target.stat().st_size
    return stats


def extract_once(archive: Path, dest: Path) -> Extracted | None:
    if dest.exists():
        return None
    partial = dest.with_name(dest.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    stats = extract(archive, partial)
    partial.rename(dest)
    return stats
