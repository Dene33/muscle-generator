"""Unpack every zip in raw/ into extracted/<source>/<zip name>/, refusing paths that escape, links, and huge files."""
import sys, zipfile, pathlib, stat
raw, out = map(pathlib.Path, sys.argv[1:3])
for z in sorted(raw.glob('*/*.zip')):
    if z.parent.name == 'git': continue
    dst = out / z.parent.name / z.stem
    if dst.exists(): continue
    n = skip = 0; total = 0
    with zipfile.ZipFile(z) as f:
        for i in f.infolist():
            p = (dst / i.filename).resolve()
            if i.is_dir() or '__MACOSX' in i.filename or i.filename.endswith('.DS_Store'): continue
            link = stat.S_ISLNK(i.external_attr >> 16)
            if link or not p.is_relative_to(dst.resolve()) or i.file_size > 400e6 or total > 3e9: skip += 1; continue
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(f.read(i)); n += 1; total += i.file_size
    print(z.parent.name, z.name, n, 'files', round(total/1e6), 'MB', 'skipped', skip)
