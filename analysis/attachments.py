"""Read every downloaded leg model, list each muscle's two ends, and measure how far each end is from the bone it is said to sit on.
Usage: python -I -W ignore attachments.py <data/extracted> <out.json>
Distances are to the nearest point of the bone meshes drawn on that body, divided by the size of those meshes (largest extent)."""
import sys, re, json, pathlib, collections
import numpy as np, trimesh
import xml.etree.ElementTree as ET
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

nums = lambda s: np.array([float(x) for x in s.split()]) if s else None
def parse(p):
    s = p.read_text(errors='replace'); s = re.sub(r'(</?\w+)::', r'\1_', s)
    return ET.fromstring(re.sub(r'^\s*<\?xml[^>]*\?>', '', s))
def load(path):
    e = path.suffix.lower()
    if e in ('.obj', '.stl', '.ply'):
        m = trimesh.load(path, process=False, force='mesh'); return np.asarray(m.vertices), np.asarray(m.faces)
    if e == '.vtp':
        return read_vtp(path)
    if e == '.asc':
        L = path.read_text(errors='replace').split('\n'); i = next(k for k, l in enumerate(L) if len(l.split()) == 2 and l.split()[0].isdigit())
        n = int(L[i].split()[0]); v = np.array([l.split()[:3] for l in L[i+2:i+2+n]], float); return v, np.zeros((0, 3), int)
    raise ValueError(e)
def read_vtp(path):
    """VTK PolyData: ascii, inline base64 ('binary') or raw/base64 appended data, optional zlib."""
    import base64, zlib
    raw = path.read_bytes(); k = raw.find(b'<AppendedData'); app = b''; enc = 'raw'
    if k >= 0:
        tag = raw[k:raw.index(b'>', k)+1].decode(); enc = 'base64' if 'base64' in tag else 'raw'
        a = raw.index(b'_', k) + 1; app = raw[a:raw.rindex(b'</AppendedData>')]
        if enc == 'raw': app = app.rstrip()  # trailing newline only
        xml = raw[:k] + b'</VTKFile>'
    else: xml = raw
    t = ET.fromstring(xml); comp = t.get('compressor'); H = np.uint64 if t.get('header_type') == 'UInt64' else np.uint32
    dt = {'Float32': np.float32, 'Float64': np.float64, 'Int32': np.int32, 'Int64': np.int64, 'UInt32': np.uint32, 'UInt64': np.uint64}
    def decode(blob, typ):
        hs = np.dtype(H).itemsize
        if comp:
            nb = int(np.frombuffer(blob[:hs], H)[0]); hdr = np.frombuffer(blob[:hs*(3+nb)], H); sizes = hdr[3:]
            out, o = b'', hs*(3+nb)
            for c in sizes: out += zlib.decompress(blob[o:o+int(c)]); o += int(c)
            return np.frombuffer(out, dt[typ])
        n = int(np.frombuffer(blob[:hs], H)[0]); return np.frombuffer(blob[hs:hs+n], dt[typ])
    def arr(d):
        f = d.get('format'); typ = d.get('type')
        if f == 'ascii': return np.array((d.text or '').split(), float)
        if f == 'binary': return decode(base64.b64decode((d.text or '').strip()), typ)
        o = int(d.get('offset'))
        if enc == 'raw': return decode(app[o:], typ)
        return decode(base64.b64decode(app[o:]), typ)
    v = arr(t.find('.//Points/DataArray')).astype(float).reshape(-1, 3); f = []
    po = t.find('.//Polys')
    if po is not None:
        d = {x.get('Name'): x for x in po.iter('DataArray')}
        c = arr(d['connectivity']).astype(int); o = arr(d['offsets']).astype(int); a = 0
        for b in o:
            q = c[a:b]; f += [(q[0], q[j], q[j+1]) for j in range(1, len(q)-1)]; a = b
    return v, np.array(f, int).reshape(-1, 3)
def cloud(v, f):
    if len(f):
        m = trimesh.Trimesh(v, f, process=False)
        if m.area > 0: return np.vstack([v, trimesh.sample.sample_surface(m, 8000, seed=0)[0]])
    return v
def body_meshes(t):
    g = collections.defaultdict(list)
    for b in t.iter('Body'):
        n = b.get('name')
        vo = b.find('VisibleObject')
        if vo is not None:
            s0 = nums(vo.findtext('scale_factors')); s0 = np.ones(3) if s0 is None else s0
            for f in (vo.findtext('geometry_files') or '').split():
                g[n].append((f, s0, np.eye(3), np.zeros(3)))
            for d in vo.iter('DisplayGeometry'):
                f = (d.findtext('geometry_file') or '').strip()
                if not f: continue
                s = nums(d.findtext('scale_factors')); tr = nums(d.findtext('transform')); tr = np.zeros(6) if tr is None else tr
                g[n].append((f, (np.ones(3) if s is None else s)*s0, R.from_euler('XYZ', tr[:3]).as_matrix(), tr[3:]))
        def meshes(node, rot, tra):
            ag = node.find('attached_geometry')
            for m in (ag.iter('Mesh') if ag is not None else []):
                f = (m.findtext('mesh_file') or '').strip(); s = nums(m.findtext('scale_factors'))
                if f: g[n].append((f, np.ones(3) if s is None else s, rot, tra))
            for c in node.findall('components/PhysicalOffsetFrame'):
                tt = nums(c.findtext('translation')); oo = nums(c.findtext('orientation'))
                tt = np.zeros(3) if tt is None else tt; oo = np.zeros(3) if oo is None else oo
                meshes(c, rot @ R.from_euler('XYZ', oo).as_matrix(), tra + rot @ tt)
        meshes(b, np.eye(3), np.zeros(3))
    return g

def main():
    root, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])

    MODELS = {  # one model per body; (path, side kept, licence)
     'alligator': 'alligator/osim_analysis/osim_analysis_ver3/osim/Alligator_hind_al05_scaled.osim',
     'coelophysis (Bishop)': 'coelophysis/OpenSim_Model_Files/Coelophysis_variant_1.osim',
     'gracilisuchus': 'gracilisuchus/Gracilisuchus/Gracilisuchus_FINAL_April2025.osim',
     'riojasuchus': 'riojasuchus/Riojasuchus/Riojasuchus_2024_FINALJAnat.osim',
     'lagosuchus/marasuchus (2024)': 'lagosuchus/Marasuchus_2024v4model/Marasuchus_2024v4.osim',
     'tinamou': 'tinamou/S1_model/DDT09_Tinamou_Model.osim',
     'ostrich (Hutchinson)': 'ostrich_hutchinson/Models_and_Motion/Ostrich_Run_Rigid_Tendon.osim',
     'australopithecus': 'australopithecus/Wiseman_dataset/Wiseman_dataset/Wiseman_afarensis_staticModel.osim',
     'horse': 'horse/Horse ICB/Models and model data/Equus_ferus_caballus_19D50M_ICB_v1.osim',
     'emu': 'emu/Models and code/Models and code/Models/Dromaius_model_v4_intermed.osim',
     'guinea fowl': 'guinea_fowl/GuineaFowl2020a/GuineaFowl2020a/GuineaFowl2019V2_4.0.osim',
     'mouse': 'mouse/Mouse_hindlimb_2024/Mouse_hindlimb_2024.osim',
     'rat': 'rat/rat_hindlimb_0.2/rat_hindlimb_0.2.osim',
     'sheep': 'sheep/Sheep Hind Limb Model Lerner et al/Sheep_Hind_Limb_Model_Package_Lerner_et_al/Sheep_Hind_Limb_Model_Lerner_et_al.osim',
     'cat': 'cat/Cat Hindlimb/Cat_hindlimb/cat_hindlimb.osim',
    }
    for p in sorted((root/'primates').rglob('*odel.osim')):
        if 'Base' not in p.name: MODELS[p.parent.name.lower()] = str(p.relative_to(root))
    for p in sorted((root/'archosaurs13').rglob('*.osim')): MODELS[p.parent.name.lower()+' (Allen)'] = str(p.relative_to(root))
    result, table = {}, []
    for name, rel in MODELS.items():
        p = root/rel
        try: t = parse(p)
        except Exception as e: print(name, 'UNREADABLE', e); continue
        disk = {}
        for q in list(p.parent.parent.rglob('*')) + list(p.parent.rglob('*')):
            if q.is_file(): disk[q.name.lower()] = q
        tree, size, missing, bad = {}, {}, 0, 0
        for b, L in body_meshes(t).items():
            pts = []
            for f, s, rot, tra in L:
                q = disk.get(pathlib.PurePath(f.replace('\\', '/')).name.lower())
                if q is None: missing += 1; continue
                try: v, fa = load(q)
                except Exception: bad += 1; continue
                pts.append(cloud(v*s, fa) @ rot.T + tra)
            if pts: P = np.vstack(pts); tree[b] = cKDTree(P); size[b] = np.ptp(P, axis=0).max()
        mus = []
        for m in t.iter():
            if 'Muscle' not in m.tag or m.tag.endswith(('Set', 'Point', 'Wrap')): continue
            gp = m.find('GeometryPath')
            if gp is None: gp = m if (m.find('PathPointSet') is not None or m.find('MusclePointSet') is not None) else None
            if gp is None: continue
            pp = [x for x in gp.iter() if x.tag in ('PathPoint', 'ConditionalPathPoint', 'MovingPathPoint', 'MusclePoint', 'MuscleViaPoint', 'MovingMusclePoint')]
            e = []
            for x in pp:
                b = x.findtext('body') or x.findtext('socket_parent_frame') or x.findtext('socket_parent_frame_connectee_name') or ''
                b = b.strip().split('/')[-1]; loc = nums(x.findtext('location'))
                if loc is not None: e.append((b, loc))
            if len(e) < 2: continue
            row = dict(name=m.get('name'), origin=[e[0][0], e[0][1].tolist()], insertion=[e[-1][0], e[-1][1].tolist()], via=len(e)-2, path=[[b, l.tolist()] for b, l in e])
            for k, (b, l) in (('d_origin', e[0]), ('d_insertion', e[-1])): row[k] = float(tree[b].query(l)[0]/size[b]) if b in tree else None
            mus.append(row)
        d = [r[k] for r in mus for k in ('d_origin', 'd_insertion')]; ok = np.array([x for x in d if x is not None]); none = len(d)-len(ok)
        left = sum(bool(re.search(r'(_l$|_L$|^l_|^L_|left)', r['name'] or '')) for r in mus)
        result[name] = dict(file=rel, muscles=mus)
        q = np.percentile(ok, [50, 90, 100])*100 if len(ok) else [np.nan]*3
        print(f"{name:30s} muscles {len(mus):3d} (left-named {left:2d}) | ends without a bone mesh {none:3d} | distance to bone, % of bone size: middle {q[0]:.1f}, 90% {q[1]:.1f}, worst {q[2]:.1f} | ends within 5%: {100*(ok<.05).mean() if len(ok) else 0:.0f}% | meshes missing {missing} unreadable {bad}")
    out.write_text(json.dumps(result)); print(len(result), 'bodies,', sum(len(v['muscles']) for v in result.values()), 'muscles')

if __name__ == "__main__": main()
