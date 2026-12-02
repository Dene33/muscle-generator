"""Milestone 1, first picture: give the gibbon's bones muscles borrowed from six other apes, grow non-overlapping volumes, write a .glb.

Run: .venv/bin/python -I -W ignore analysis/m1_first_picture.py data results/m1
CPU only. Steps (numbers match the printed log):
 1 fit each donor bone onto the matching gibbon bone (move, turn, scale, then a mild stretch) and carry the muscle points over
 2 attachments = median of the six carried ends, snapped onto the gibbon bone; via points from the donor that agrees best
 3 route: paths are pushed out of bone on a voxel grid and smoothed
 4 target volume per muscle: human volume (Rajagopal 2016: force x optimal fibre length / 60 N/cm2) scaled by leg length cubed
 5 grow: every free voxel goes to at most one muscle (weighted nearest-belly rule with a per-muscle volume budget), so overlap is impossible
 6 meshes: smooth closed surface per muscle; overlap between meshes and with bone is measured, not assumed
 7 score against the real gibbon (which was hidden), write .glb (bones, volumes, lines with thickness) and report.json
"""
import sys, json, re, pathlib, math, struct, time
import numpy as np, trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

DATA, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
TARGET = 'gibbon'; DONORS = ['bonobo', 'chimpanzee', 'gorilla', 'orangutan', 'siamang', 'macaque']
SIGMA = 0.3e6        # natural-muscle preset, Pa (reported only)
rng = np.random.default_rng(0); T0 = time.time()
base = lambda n: re.sub(r'(^[rR]_|_[rR]$)', '', n)
log = lambda *a: print(f'[{time.time() - T0:6.1f}s]', *a, flush=True)

# ---------------------------------------------------------------- load
def load_leg(id_):
    L = json.load(open(DATA / 'legs' / id_ / 'leg.json')); bones = {}
    for b in L['bones']:
        if not b['mesh']: continue
        key = 'hallux' if 'hallux' in b['name'].lower() else b['label']
        bones[key] = dict(name=b['name'], mesh=trimesh.load(DATA / 'legs' / id_ / b['mesh'], process=False))
    name2key = {v['name']: k for k, v in bones.items()}
    return L, bones, name2key
def surf(m, n):
    p = trimesh.sample.sample_surface(m, n, seed=0)[0] if m.area > 0 else np.asarray(m.vertices)
    return np.asarray(p)

# ---------------------------------------------------------------- 1. bone fitting
def umeyama(P, Q, scale=True):
    mp, mq = P.mean(0), Q.mean(0); X, Y = P - mp, Q - mq
    U, S, Vt = np.linalg.svd(Y.T @ X / len(P)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / X.var(0).sum() if scale else 1.0
    A = s * R; return A, mq - A @ mp
def fit(P, Q, iters=40):
    """Affine map A,t taking donor points P onto target points Q: PCA start (4 proper sign choices), similarity ICP, then affine ICP."""
    tq = cKDTree(Q); tp = cKDTree(P); best = None
    def axes(X):
        w, v = np.linalg.eigh(np.cov((X - X.mean(0)).T)); return w[::-1], v[:, ::-1]
    wp, vp = axes(P); wq, vq = axes(Q)
    for sx, sy in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        F = np.diag([sx, sy, sx * sy]); R0 = vq @ F @ vp.T
        if np.linalg.det(R0) < 0: R0 = vq @ np.diag([sx, sy, -sx * sy]) @ vp.T
        A = math.sqrt(wq.sum() / wp.sum()) * R0; t = Q.mean(0) - A @ P.mean(0)
        for k in range(iters):
            X = P @ A.T + t; d, j = tq.query(X)
            keep = d <= np.quantile(d, .9); A, t = umeyama(P[keep], Q[j[keep]])
        err = tq.query(P @ A.T + t)[0].mean() + cKDTree(P @ A.T + t).query(Q)[0].mean()
        if best is None or err < best[0]: best = (err, A, t)
    _, A, t = best
    for k in range(15):   # affine refinement, symmetric correspondences
        X = P @ A.T + t; d, j = tq.query(X); keep = d <= np.quantile(d, .9)
        src = np.r_[P[keep], P[tp.query(Q @ np.linalg.inv(A).T - np.linalg.inv(A) @ t)[1]]]
        dst = np.r_[Q[j[keep]], Q]
        H = np.c_[src, np.ones(len(src))]; M, *_ = np.linalg.lstsq(H, dst, rcond=None)
        A_aff, t_aff = M[:3].T, M[3]
        A, t = 0.5 * A + 0.5 * A_aff, 0.5 * t + 0.5 * t_aff   # damped step keeps it close to a similarity
    X = P @ A.T + t; err = 0.5 * (tq.query(X)[0].mean() + cKDTree(X).query(Q)[0].mean())
    return A, t, err

# ---------------------------------------------------------------- human volumes (cm3) for the ape muscle names
HUMAN = {}   # Rajagopal 2016, right leg: V = F * Lopt / 60 N/cm2
import xml.etree.ElementTree as ET
_r = ET.fromstring(re.sub(r'^\s*<\?xml[^>]*\?>', '', open(DATA / 'raw/rajagopal/Rajagopal2016.osim', errors='replace').read()))
for m in _r.iter():
    if 'Muscle' in m.tag and m.find('max_isometric_force') is not None and (m.get('name') or '').endswith('_r'):
        HUMAN[m.get('name')[:-2]] = float(m.findtext('max_isometric_force')) * float(m.findtext('optimal_fiber_length')) / 60e4 * 1e6
H = lambda *k: sum(HUMAN[x] for x in k)
APE2HUMAN = dict(AB=H('addbrev'), AL=H('addlong'), AM=H('addmagDist', 'addmagIsch', 'addmagMid', 'addmagProx'), BFL=H('bflh'), BFS=H('bfsh'),
                 EHL=H('ehl'), FHL=H('fhl'), GMax=H('glmax1', 'glmax2', 'glmax3'), GMed=H('glmed1', 'glmed2', 'glmed3'), GMin=H('glmin1', 'glmin2', 'glmin3'),
                 GRA=H('grac'), ILI=H('iliacus'), LG=H('gaslat'), MG=H('gasmed'), PB=H('perbrev'), PECT=55.0, PIRI=H('piri'), PL=H('perlong'),
                 RF=H('recfem'), SAR=H('sart'), SM=H('semimem'), SOL=H('soleus'), ST=H('semiten'), TA=H('tibant'), TP=H('tibpost'),
                 VI=H('vasint'), VL=H('vaslat'), VMed=H('vasmed'))
for d in 'II III IV V'.split(): APE2HUMAN['EDL_TENDON' + d] = H('edl') / 4; APE2HUMAN['FDL_TENDON' + d] = H('fdl') / 4
# PECT: Rajagopal has no pectineus; 55 cm3 is the BodyParts3D mesh's signed volume (its estimates agreed within 1.5x for this muscle)

# ---------------------------------------------------------------- main
TL, TB, tkey = load_leg(TARGET)
log('target', TARGET, 'bones', list(TB))
TQ = {k: surf(v['mesh'], 6000) for k, v in TB.items()}
TS = {k: cKDTree(surf(v['mesh'], 60000)) for k, v in TB.items()}            # for snapping onto the surface
TSP = {k: surf(v['mesh'], 60000) for k, v in TB.items()}
fits = {}; carried = {}
for dn in DONORS:
    DL, DB, dkey = load_leg(dn)
    for k in DB:
        if k not in TB: continue
        A, t, err = fit(surf(DB[k]['mesh'], 6000), TQ[k]); fits[(dn, k)] = (A, t, err)
    for m in DL['muscles']:
        pts = []
        for p in m['path']:
            k = dkey.get(p['bone'])
            if k is None or (dn, k) not in fits: pts = None; break
            A, t, _ = fits[(dn, k)]; pts.append((k, A @ np.array(p['world']) + t))
        if pts: carried.setdefault(base(m['name']), {})[dn] = pts
    log('1 fitted', dn, ' '.join(f"{k}:{fits[(dn, k)][2] * 1000:.1f}mm" for k in DB if (dn, k) in fits))

def snap(k, x): return TSP[k][TS[k].query(x)[1]]
muscles = {}
for name, by in carried.items():
    if len(by) < 3: continue
    ok = [d for d in by if by[d][0][0] == by[list(by)[0]][0][0] and by[d][-1][0] == by[list(by)[0]][-1][0]]
    o_k, i_k = by[ok[0]][0][0], by[ok[0]][-1][0]
    o = snap(o_k, np.median([by[d][0][1] for d in ok], 0)); i = snap(i_k, np.median([by[d][-1][1] for d in ok], 0))
    best = min(ok, key=lambda d: np.linalg.norm(by[d][0][1] - o) + np.linalg.norm(by[d][-1][1] - i))
    seq = lambda d: tuple(k for k, _ in by[d])                     # via points: median over donors with the same sequence of bones
    common = max({seq(d) for d in ok}, key=lambda q: sum(seq(d) == q for d in ok)); same = [d for d in ok if seq(d) == common]
    if len(same) >= 3: via = [np.median([by[d][j][1] for d in same], 0) for j in range(1, len(common) - 1)]; best = f'median of {len(same)}'
    else: via = [x for _, x in by[best][1:-1]]
    muscles[name] = dict(origin=(o_k, o), insertion=(i_k, i), path=np.array([o] + via + [i]), donors=len(ok), via_from=best)
log('2 attachments for', len(muscles), 'muscles')

# ---------------------------------------------------------------- 3. grid, bones, routing
femur_len = np.ptp(TB['femur']['mesh'].vertices, 0).max(); shank_len = np.ptp(TB['shank']['mesh'].vertices, 0).max()
leg_len = femur_len + shank_len
HL, HB, _ = load_leg('human'); human_leg = np.ptp(HB['femur']['mesh'].vertices, 0).max() + np.ptp(HB['shank']['mesh'].vertices, 0).max()
scale = leg_len / human_leg
for n, m in muscles.items(): m['target_cm3'] = APE2HUMAN[n] * scale ** 3
h = leg_len / 330                                            # voxel edge
allv = np.vstack([v['mesh'].vertices for v in TB.values()])
rmax = max((m['target_cm3'] * 1e-6 / (math.pi * np.linalg.norm(np.diff(m['path'], axis=0), axis=1).sum() * .5)) ** .5 for m in muscles.values())
P_all = np.vstack([m['path'] for m in muscles.values()])
lo = P_all.min(0) - 4 * rmax; hi = P_all.max(0) + 4 * rmax; shape = np.ceil((hi - lo) / h).astype(int) + 1
log(f'3 leg {leg_len * 100:.1f} cm (human {human_leg * 100:.1f} cm, scale {scale:.3f}); voxel {h * 1000:.2f} mm; grid {shape.tolist()} = {np.prod(shape) / 1e6:.1f} M')
ijk = lambda x: np.clip(np.round((np.asarray(x) - lo) / h).astype(int), 0, shape - 1)
bone = np.zeros(shape, bool); keys = list(TB)
for bi, k in enumerate(keys, 1):
    m = TB[k]['mesh']; n = int(m.area / (h * .4) ** 2) + 1000
    q = np.round((surf(m, min(n, 3_000_000)) - lo) / h).astype(int); q = q[np.all((q >= 0) & (q < shape), 1)]
    if not len(q): continue
    a0 = np.maximum(q.min(0) - 3, 0); b0 = np.minimum(q.max(0) + 4, shape)
    occ = np.zeros(b0 - a0, bool); qq = q - a0; occ[qq[:, 0], qq[:, 1], qq[:, 2]] = True
    occ = ndimage.binary_fill_holes(ndimage.binary_closing(occ, iterations=2))
    bone[a0[0]:b0[0], a0[1]:b0[1], a0[2]:b0[2]] |= occ
dist = ndimage.distance_transform_edt(~bone, sampling=h).astype(np.float32)
BT = {k: cKDTree(TSP[k]) for k in TB}
def nearest_bone(X):
    d = np.array([BT[k].query(X)[0] for k in keys]); return np.array(keys)[d.argmin(0)]
log('3 bone voxels', int(bone.sum()), 'of', bone.size)
def sample_grid(F, x):
    return ndimage.map_coordinates(F, ((np.asarray(x) - lo) / h).T, order=1, mode='nearest')
def grad(x):
    e = np.eye(3) * h; return np.array([(sample_grid(dist, x + e[c]) - sample_grid(dist, x - e[c])) / (2 * h) for c in range(3)]).T
def route(P):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; n = max(int(L[-1] / h), 8)
    s = np.linspace(0, L[-1], n); X = np.array([np.interp(s, L, P[:, c]) for c in range(3)]).T
    margin = 1.5 * h
    for it in range(80):
        inner = slice(2, -2)
        d = sample_grid(dist, X[inner]); bad = d < margin
        if not bad.any(): break
        g = grad(X[inner]); g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
        Y = X[inner]; Y[bad] += g[bad] * h; X[inner] = Y
        X[2:-2] = .5 * X[2:-2] + .25 * (X[1:-3] + X[3:-1])   # smooth
    return X
for n, m in muscles.items():
    m['line'] = route(m['path']); d = sample_grid(dist, m['line'][3:-3]); m['line_inside_bone'] = float((d <= 0).mean()) if len(d) else 0.0
log('3 routed; lines still touching bone (share of samples), worst:', round(max(m['line_inside_bone'] for m in muscles.values()), 3))

# ---------------------------------------------------------------- 4/5. bellies and growth
def belly(m):
    X = m['line']; k = nearest_bone(X); best = (0, 0, 0)
    a = 0
    for b in range(1, len(X) + 1):
        if b == len(X) or k[b] != k[a]:
            seg = np.linalg.norm(np.diff(X[a:b], axis=0), axis=1).sum() if b - a > 1 else 0
            if seg > best[0]: best = (seg, a, b)
            a = b
    _, a, b = best; n = len(X); a = max(a, int(.05 * n)); b = min(b, int(.95 * n)); b = max(b, a + 3)
    return X[a:b]
UNIT = {n: re.sub(r'_TENDON\w+$', '', n) for n in muscles}          # EDL_TENDONII..V -> EDL, FDL_TENDONII..V -> FDL
NM = sorted(set(UNIT.values())); members = {u: [n for n in muscles if UNIT[n] == u] for u in NM}
target = np.array([sum(muscles[n]['target_cm3'] for n in members[u]) * 1e-6 for u in NM]); cand = []
for mi, u in enumerate(NM):
    m = muscles[members[u][0]]; S = belly(m); t = np.linspace(0, 1, len(S)); prof = .35 + .65 * np.sin(np.pi * t) ** .7
    Lb = np.linalg.norm(np.diff(S, axis=0), axis=1).sum(); r = (target[mi] / (math.pi * Lb * (prof ** 2).mean())) ** .5
    w = r * prof
    for n in members[u]: muscles[n].update(belly=S, belly_len=Lb, radius=r, w=w, unit=u)
    R = 3.5 * r * prof.max() + 2 * h
    a = np.maximum(ijk(S.min(0) - R), 0); b = np.minimum(ijk(S.max(0) + R) + 1, shape)
    g = np.stack(np.meshgrid(*[np.arange(a[c], b[c]) for c in range(3)], indexing='ij'), -1).reshape(-1, 3)
    g = g[~bone[g[:, 0], g[:, 1], g[:, 2]]]; x = lo + g * h
    k = min(8, len(S)); dd, jj = cKDTree(S).query(x, k=k, distance_upper_bound=R)
    if k == 1: dd, jj = dd[:, None], jj[:, None]
    sc = np.where(np.isfinite(dd), dd / w[np.minimum(jj, len(S) - 1)], np.inf).min(1)
    keep = np.isfinite(sc); cand.append((np.ravel_multi_index(g[keep].T, shape).astype(np.int64), sc[keep].astype(np.float32)))
log('4 volume units', len(NM), '(toe slips merged); candidates per unit (k voxels):', int(np.mean([len(c[0]) for c in cand]) / 1000), 'mean')
vox = h ** 3
allf = np.concatenate([c[0] for c in cand]); raw = np.concatenate([c[1] for c in cand]); allm = np.concatenate([np.full(len(c[0]), i, np.int16) for i, c in enumerate(cand)])
o = np.argsort(allf, kind='stable'); allf, raw, allm = allf[o], raw[o], allm[o]; del cand
starts = np.flatnonzero(np.r_[True, allf[1:] != allf[:-1]]); seg = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(allf)]))
tau = np.full(len(NM), float(np.median(raw)))
for it in range(800):
    nrm = raw / tau[allm]; nrm[nrm >= 1] = np.inf
    mn = np.minimum.reduceat(nrm, starts); hit = np.isfinite(nrm) & (nrm == mn[seg])
    s_hit = seg[hit]; first = np.r_[True, s_hit[1:] != s_hit[:-1]]
    win_f, win_m = allf[hit][first], allm[hit][first]
    vol = np.bincount(win_m, minlength=len(NM)) * vox; ratio = target / np.maximum(vol, vox)
    if np.all(np.abs(ratio - 1) < .02): break
    tau *= np.clip(ratio, .9, 1.1) ** (1 / 3)
owner = np.full(np.prod(shape), -1, np.int16); owner[win_f] = win_m; owner = owner.reshape(shape); del nrm, hit, seg
for i, u in enumerate(NM):   # keep each muscle in one piece (the piece touching its belly)
    msk = owner == i
    if not msk.any(): continue
    lab, nl = ndimage.label(msk, structure=np.ones((3, 3, 3)))
    if nl > 1:
        seeds = ijk(muscles[members[u][0]]['belly']); ids = np.bincount(lab[tuple(seeds.T)], minlength=nl + 1); ids[0] = 0
        keep = ids.argmax() if ids.max() > 0 else np.bincount(lab.ravel())[1:].argmax() + 1
        owner[msk & (lab != keep)] = -1
vol = np.array([(owner == i).sum() * vox for i in range(len(NM))])
log(f'5 grown after {it + 1} rounds; volume reached / target: median {np.median(vol / target):.2f}, min {np.min(vol / target):.2f} ({NM[int(np.argmin(vol / target))]}), max {np.max(vol / target):.2f} ({NM[int(np.argmax(vol / target))]})')

# ---------------------------------------------------------------- 6. meshes and checks
import manifold3d as mf
def to_manifold(tm):
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(tm.vertices, np.float32), tri_verts=np.asarray(tm.faces, np.uint32)))
meshes = {}
for i, n in enumerate(NM):
    msk = owner == i
    if not msk.any(): continue
    a = np.maximum(np.argwhere(msk).min(0) - 3, 0); b = np.minimum(np.argwhere(msk).max(0) + 4, shape)
    sub = ndimage.gaussian_filter(msk[a[0]:b[0], a[1]:b[1], a[2]:b[2]].astype(np.float32), .8)
    sub = np.pad(sub, 1)
    if sub.max() <= .55: continue
    v, f, _, _ = measure.marching_cubes(sub, .55)
    tm = trimesh.Trimesh(lo + (v - 1 + a) * h, f[:, ::-1], process=True)
    if tm.volume < 0: tm.invert()
    meshes[n] = tm
log('6 meshes', len(meshes), 'watertight', sum(m.is_watertight for m in meshes.values()))
MF = {n: to_manifold(m) for n, m in meshes.items()}
pairs = []; names = list(meshes)
for x in range(len(names)):
    for y in range(x + 1, len(names)):
        A_, B_ = meshes[names[x]].bounds, meshes[names[y]].bounds
        if np.all(A_[0] <= B_[1]) and np.all(B_[0] <= A_[1]):
            v = (MF[names[x]] ^ MF[names[y]]).volume() if hasattr(mf.Manifold, '__xor__') else MF[names[x]].intersect(MF[names[y]]).volume()
            pairs.append((names[x], names[y], v))
ov = [p for p in pairs if p[2] > 0]
log(f'6 mesh pairs checked {len(pairs)}; overlapping {len(ov)}; total overlap {sum(p[2] for p in ov) * 1e6:.4f} cm3 '
    f'({sum(p[2] for p in ov) / sum(m.volume for m in meshes.values()) * 100:.4f}% of muscle volume)')
depth = ndimage.distance_transform_edt(bone, sampling=h).astype(np.float32)      # inside bone: distance to the nearest free voxel
inb = {}
for n, m in meshes.items():
    dpt = sample_grid(depth, m.vertices); inb[n] = dict(share_deeper_than_1_voxel=float((dpt > h).mean()), max_depth_mm=float(dpt.max() * 1000))
log('6 muscle surface inside bone deeper than one voxel: median share', round(float(np.median([v['share_deeper_than_1_voxel'] for v in inb.values()])), 4),
    'worst share', round(max(v['share_deeper_than_1_voxel'] for v in inb.values()), 4), '; deepest', round(max(v['max_depth_mm'] for v in inb.values()), 2), 'mm')

# ---------------------------------------------------------------- 7. score against the real gibbon
real = {base(m['name']): m for m in TL['muscles']}; errs = []
for n, m in muscles.items():
    r = real.get(n)
    if not r: continue
    eo = np.linalg.norm(m['origin'][1] - np.array(r['path'][0]['world'])); ei = np.linalg.norm(m['insertion'][1] - np.array(r['path'][-1]['world']))
    same = tkey.get(r['path'][0]['bone']) == m['origin'][0] and tkey.get(r['path'][-1]['bone']) == m['insertion'][0]
    m['err_origin'], m['err_insertion'], m['same_bones'] = eo / femur_len, ei / femur_len, bool(same); errs += [eo / femur_len, ei / femur_len]
errs = np.array(errs)
log(f'7 attachment error / femur length: median {np.median(errs) * 100:.1f}%, 90% {np.percentile(errs, 90) * 100:.1f}%, worst {errs.max() * 100:.1f}%; '
    f'both ends on the right bone: {sum(m.get("same_bones", False) for m in muscles.values())}/{len(muscles)}')

# ---------------------------------------------------------------- write .glb
def tube(X, R, k=14):
    t = np.gradient(X, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    a = np.cross(t, [0, 0, 1.]); bad = np.linalg.norm(a, axis=1) < 1e-3; a[bad] = np.cross(t[bad], [0, 1., 0])
    a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(t, a); ang = np.linspace(0, 2 * np.pi, k, endpoint=False)
    V = (X[:, None, :] + R[:, None, None] * (np.cos(ang)[None, :, None] * a[:, None, :] + np.sin(ang)[None, :, None] * b[:, None, :])).reshape(-1, 3)
    F = []
    for i in range(len(X) - 1):
        for j in range(k):
            p, q = i * k + j, i * k + (j + 1) % k; F += [(p, q, q + k), (p, q + k, p + k)]
    V = np.r_[V, X[:1], X[-1:]]; c0, c1 = len(V) - 2, len(V) - 1
    F += [(c0, (j + 1) % k, j) for j in range(k)] + [(c1, (len(X) - 1) * k + j, (len(X) - 1) * k + (j + 1) % k) for j in range(k)]
    return trimesh.Trimesh(V, np.array(F), process=False)
def mat(rgb, a=1.0): return trimesh.visual.material.PBRMaterial(baseColorFactor=[*rgb, a], metallicFactor=0, roughnessFactor=.6)
import colorsys
sc = trimesh.Scene(); extras = {}
for k, v in TB.items():
    m = v['mesh'].copy(); m.visual = trimesh.visual.TextureVisuals(material=mat([.92, .89, .80])); sc.add_geometry(m, node_name=f'bone_{k}', geom_name=f'bone_{k}')
    extras[f'bone_{k}'] = dict(kind='bone', label=k, source_name=v['name'])
for i, u in enumerate(NM):
    col = colorsys.hsv_to_rgb((i * .618) % 1, .55, .75)
    if u in meshes:
        g = meshes[u].copy(); g.visual = trimesh.visual.TextureVisuals(material=mat(col)); sc.add_geometry(g, node_name=f'muscle_{u}', geom_name=f'muscle_{u}')
        extras[f'muscle_{u}'] = dict(kind='muscle', name=u, slips=members[u], record=next((x['record'] for x in TL['muscles'] if base(x['name']) == members[u][0]), None),
                                     target_volume_cm3=round(float(target[i] * 1e6), 2), volume_cm3=round(float(vol[i] * 1e6), 2),
                                     belly_length_cm=round(muscles[members[u][0]]['belly_len'] * 100, 2),
                                     force_natural_muscle_N=round(float(vol[i] / max(muscles[members[u][0]]['belly_len'], 1e-6) * SIGMA), 1))
for n in muscles:
    m = muscles[n]; i = NM.index(m['unit']); col = colorsys.hsv_to_rgb((i * .618) % 1, .55, .75)
    X = m['line']; S = m['belly']; dB = cKDTree(S).query(X)[0]; prof_r = np.interp(cKDTree(S).query(X)[1], np.arange(len(S)), m['w'])
    R = np.where(dB < 1.5 * h, prof_r * .45, max(.12 * m['radius'], .6 * h))
    tb = tube(X, R); tb.visual = trimesh.visual.TextureVisuals(material=mat(col)); sc.add_geometry(tb, node_name=f'line_{n}', geom_name=f'line_{n}')
    extras[f'line_{n}'] = dict(kind='line', name=n, volume=f'muscle_{m["unit"]}', record=next((x['record'] for x in TL['muscles'] if base(x['name']) == n), None),
                               origin=dict(bone=m['origin'][0], point=m['origin'][1].round(5).tolist()), insertion=dict(bone=m['insertion'][0], point=m['insertion'][1].round(5).tolist()),
                               donors=m['donors'], via_points_from=m['via_from'])
glb = OUT / f'{TARGET}.glb'; data = sc.export(file_type='glb')
jl = struct.unpack_from('<I', data, 12)[0]; J = json.loads(data[20:20 + jl])     # add per-node extras to the glTF JSON chunk
for nd in J.get('nodes', []):
    if nd.get('name') in extras: nd['extras'] = extras[nd['name']]
J.setdefault('asset', {})['extras'] = dict(made_by='muscle-generator milestone 1', target=TARGET, donors=DONORS, units='m',
                                           volumes='human Rajagopal 2016 scaled by leg length cubed', preset='natural muscle 0.3 MPa (reported only)')
js = json.dumps(J, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
rest = data[20 + jl:]; out = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + len(rest)) + struct.pack('<II', len(js), 0x4E4F534A) + js + rest
glb.write_bytes(out)
rep = dict(target=TARGET, donors=DONORS, voxel_mm=h * 1000, leg_length_cm=leg_len * 100, scale_to_human=scale,
           bone_fit_error_mm={f'{d}:{k}': round(v[2] * 1000, 2) for (d, k), v in fits.items()},
           attachment_error_share_of_femur=dict(median=float(np.median(errs)), p90=float(np.percentile(errs, 90)), worst=float(errs.max())),
           overlap=dict(pairs_checked=len(pairs), overlapping=len(ov), volume_cm3=float(sum(p[2] for p in ov) * 1e6), pairs=[(a, b, v * 1e6) for a, b, v in ov]),
           
           volumes={u: dict(extras.get(f'muscle_{u}', {}), volume_ratio=float(vol[i] / target[i]), surface_in_bone=inb.get(u)) for i, u in enumerate(NM)},
           lines={n: dict(extras[f'line_{n}'], err_origin=muscles[n].get('err_origin'), err_insertion=muscles[n].get('err_insertion'),
                          same_bones=muscles[n].get('same_bones'), line_inside_bone=muscles[n]['line_inside_bone']) for n in muscles})
(OUT / 'report.json').write_text(json.dumps(rep, indent=1))
cam = dict(center=allv.mean(0).tolist(), up=(np.vstack([TQ['pelvis']]).mean(0) - TQ['toes'].mean(0)).tolist(), size=float(np.ptp(allv, 0).max()))
(OUT / 'camera.json').write_text(json.dumps(cam))
log('wrote', glb, f'{glb.stat().st_size / 1e6:.1f} MB', 'and report.json')
