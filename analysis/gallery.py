"""Draw every leg in data/legs: bones grey, muscles as lines coloured by homology group. Side view (up = toes to pelvis).
Usage: python -I gallery.py <data/legs> <out.png>"""
import sys, json, pathlib, colorsys
import numpy as np, trimesh, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
root, out = pathlib.Path(sys.argv[1]), sys.argv[2]
idx = json.load(open(root / 'index.json'))
recs = sorted({m['record'] for e in idx for m in json.load(open(root / e['id'] / 'leg.json'))['muscles'] if m['record']})
col = {r: colorsys.hsv_to_rgb((i * 0.618) % 1, .75, .85) for i, r in enumerate(recs)}
n = len(idx); c = 6; r = (n + c - 1) // c
fig, axs = plt.subplots(r, c, figsize=(c * 3.2, r * 3.6))
for ax, e in zip(axs.flat, idx):
    L = json.load(open(root / e['id'] / 'leg.json'))
    pts = {b['label']: [] for b in L['bones']}; V = []
    for b in L['bones']:
        if b['mesh']:
            m = trimesh.load(root / e['id'] / b['mesh'], process=False)
            v = np.asarray(m.vertices); v = v[np.random.default_rng(0).choice(len(v), min(len(v), 4000), replace=False)]
            V.append((b['label'], v)); pts[b['label']].append(v)
    allv = np.vstack([v for _, v in V])
    lo = lambda k: np.vstack(pts[k]).mean(0) if pts.get(k) else None
    top = lo('pelvis') if lo('pelvis') is not None else lo('femur'); bot = next(x for x in (lo('toes'), lo('foot'), lo('shank')) if x is not None)
    up = top - bot; up /= np.linalg.norm(up)
    X = allv - allv.mean(0); X = X - np.outer(X @ up, up); _, _, vt = np.linalg.svd(X, full_matrices=False); side = vt[0]
    P = lambda p: np.c_[np.asarray(p) @ side, np.asarray(p) @ up]
    for lab, v in V:
        q = P(v); ax.scatter(q[:, 0], q[:, 1], s=.15, c='0.55' if lab != 'pelvis' else '0.75', linewidths=0)
    for m in L['muscles']:
        q = P([p['world'] for p in m['path']]); ax.plot(q[:, 0], q[:, 1], lw=.8, c=col.get(m['record'], (0, 0, 0)))
    ax.set_aspect('equal'); ax.axis('off')
    tag = ('extinct ' if not e['living'] else '') + ('functional ' if e['functional_groups'] else '')
    ax.set_title(f"{e['id']}  {e['muscles']} muscles\n{tag}{e['group']}", fontsize=8)
for ax in list(axs.flat)[n:]: ax.axis('off')
plt.tight_layout(); plt.savefig(out, dpi=110); print(out)
