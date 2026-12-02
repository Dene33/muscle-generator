"""Check every leg in data/legs and write the result into it.
For each muscle end: distance to the surface of the bone it is assigned to, as a share of that bone's size (`origin_off`, `insertion_off`).
A bone mesh with fewer than 50 vertices is treated as a placeholder (no real surface). Prints one line per leg and writes data/legs/summary.json.
Usage: python -I -W ignore check_dataset.py <data/legs>"""
import sys, json, pathlib
import numpy as np, trimesh
from scipy.spatial import cKDTree
root = pathlib.Path(sys.argv[1]); idx = json.load(open(root / 'index.json')); summary = []
print(f"{'leg':16s} {'muscles':>7s} {'mapped':>6s} {'groups':>6s} {'ends ok':>8s} {'off >5%':>7s} {'no bone surface':>15s}  notes")
for e in idx:
    d = root / e['id']; L = json.load(open(d / 'leg.json')); trees = {}; notes = []
    for b in L['bones']:
        if not b['mesh']: continue
        m = trimesh.load(d / b['mesh'], process=False)
        if len(m.vertices) < 50: notes.append(f"{b['name']} is a placeholder"); continue
        P = np.vstack([m.vertices, trimesh.sample.sample_surface(m, 20000, seed=0)[0]]) if m.area > 0 else np.asarray(m.vertices)
        trees[b['name']] = (cKDTree(P), np.ptp(P, axis=0).max())
    for b in L['bones']:
        if not b['mesh']: notes.append(f"{b['name']} has no mesh")
    ok = off = none = 0
    for m in L['muscles']:
        for k, p in (('origin_off', m['path'][0]), ('insertion_off', m['path'][-1])):
            t = trees.get(p['bone'])
            if t is None: m[k] = None; none += 1; continue
            m[k] = float(t[0].query(p['world'])[0] / t[1])
            if m[k] <= .05: ok += 1
            else: off += 1
    (d / 'leg.json').write_text(json.dumps(L))
    n = len(L['muscles']); mapped = sum(m['record'] is not None for m in L['muscles']); groups = len({m['record'] for m in L['muscles'] if m['record']})
    s = dict(id=e['id'], muscles=n, mapped=mapped, groups=groups, ends_ok=ok, ends_off=off, ends_no_surface=none, notes=notes)
    summary.append(s); e.update(groups=groups, ends_ok=ok, ends_off=off, ends_no_surface=none)
    print(f"{e['id']:16s} {n:7d} {mapped:6d} {groups:6d} {ok:8d} {off:7d} {none:15d}  {'; '.join(notes)}")
(root / 'summary.json').write_text(json.dumps(summary, indent=1)); (root / 'index.json').write_text(json.dumps(idx, indent=1))
t = lambda k: sum(s[k] for s in summary)
print(f"TOTAL {len(summary)} legs, {t('muscles')} muscles, {t('mapped')} mapped; ends: {t('ends_ok')} within 5%, {t('ends_off')} further, {t('ends_no_surface')} on a bone without a real mesh")
