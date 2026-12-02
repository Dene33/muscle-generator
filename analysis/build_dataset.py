"""Build one dataset of right hind legs from OpenSim, MuJoCo and SIMM models.

Usage: python -I -W ignore build_dataset.py <data folder>
Reads <data>/extracted and <data>/raw/git, writes <data>/legs/<id>/leg.json and bones/<body>.ply, and <data>/legs/index.json.
Everything is in metres, in the model's own world frame, at the model's default joint values (its rest pose).
OpenSim joints: CustomJoint, PinJoint, WeldJoint, read in the three file versions found (1.6, 3.x, 4.x). Rotations of a CustomJoint
are applied in order about their own axes (body-fixed), translations along parent-frame axes; this follows OpenSim's SpatialTransform.
"""
import sys, re, json, pathlib, collections, math
import numpy as np, trimesh
import xml.etree.ElementTree as ET
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from names import record_for
import attachments as A   # mesh readers (read_vtp, load)

DATA = pathlib.Path(sys.argv[1]); X = DATA / 'extracted'; G = DATA / 'raw' / 'git'; OUT = DATA / 'legs'
nums = lambda s: np.array([float(x) for x in s.split()]) if s and s.split() else None

# id, file, species, group, living, family, licence, source, note
BODIES = [
 ('human', 'mjc:MS-Human-700/MS-Human-700.xml', 'Homo sapiens', 'primates', True, 'mammal', 'Apache-2.0', 'https://github.com/LNSGroup/MS-Human-700', ''),
 ('bonobo', 'primates/Primate_models/Primate_models/Bonobo/bonobo_model.osim', 'Pan paniscus', 'primates', True, 'mammal', 'CC-BY-4.0', 'https://zenodo.org/records/20041122', ''),
 ('chimpanzee', 'primates/Primate_models/Primate_models/Chimpanzee/chimpanzee_model.osim', 'Pan troglodytes', 'primates', True, 'mammal', 'CC-BY-4.0', 'https://zenodo.org/records/20041122', ''),
 ('gorilla', 'primates/Primate_models/Primate_models/gorilla/Gorilla_model.osim', 'Gorilla gorilla', 'primates', True, 'mammal', 'CC-BY-4.0', 'https://zenodo.org/records/20041122', ''),
 ('orangutan', 'primates/Primate_models/Primate_models/Orangutan/Orangutan_model.osim', 'Pongo sp.', 'primates', True, 'mammal', 'CC-BY-4.0', 'https://zenodo.org/records/20041122', ''),
 ('gibbon', 'primates/Primate_models/Primate_models/gibbon/Gibbon_model.osim', 'Hylobatidae', 'primates', True, 'mammal', 'CC-BY-4.0', 'https://zenodo.org/records/20041122', ''),
 ('siamang', 'primates/Primate_models/Primate_models/Siamang/Siamang_model.osim', 'Symphalangus syndactylus', 'primates', True, 'mammal', 'CC-BY-4.0', 'https://zenodo.org/records/20041122', ''),
 ('macaque', 'primates/Primate_models/Primate_models/Macaque/Macaque_model.osim', 'Macaca sp.', 'primates', True, 'mammal', 'CC-BY-4.0', 'https://zenodo.org/records/20041122', ''),
 ('australopithecus', 'australopithecus/Wiseman_dataset/Wiseman_dataset/Wiseman_afarensis_staticModel.osim', 'Australopithecus afarensis', 'primates', False, 'mammal', 'see record', 'https://doi.org/10.17863/CAM.96503', 'reconstruction'),
 ('dog', 'mjc:MusculoskeletalDog/musculoskeletal_dog/models/dog_muscles_Millard.xml', 'Canis familiaris', 'other mammals', True, 'mammal', 'MIT', 'https://github.com/vittorione94/MusculoskeletalDog', 'forces scaled, not measured'),
 ('cat', 'cat/Cat Hindlimb/Cat_hindlimb/cat_hindlimb.osim', 'Felis catus', 'other mammals', True, 'mammal', 'none shown', 'https://simtk.org/projects/cat-hindlimb', ''),
 ('sheep', 'sheep/Sheep Hind Limb Model Lerner et al/Sheep_Hind_Limb_Model_Package_Lerner_et_al/Sheep_Hind_Limb_Model_Lerner_et_al.osim', 'Ovis aries', 'other mammals', True, 'mammal', 'CC-BY-NC (SimTK label)', 'https://simtk.org/projects/sheep_hind_limb', ''),
 ('horse', 'horse/Horse ICB/Models and model data/Equus_ferus_caballus_19D50M_ICB_v1.osim', 'Equus caballus', 'other mammals', True, 'functional', 'see SimTK', 'https://simtk.org/projects/shadowfax', 'functional muscle groups'),
 ('mouse', 'mouse/Mouse_hindlimb_2024/Mouse_hindlimb_2024.osim', 'Mus musculus', 'other mammals', True, 'mammal', 'MIT use agreement (SimTK)', 'https://simtk.org/projects/mousehindlimb', ''),
 ('rat', 'rat/rat_hindlimb_0.2/rat_hindlimb_0.2.osim', 'Rattus norvegicus', 'other mammals', True, 'mammal', 'custom / CC-BY-3.0', 'https://simtk.org/projects/rat_hlimb_model', ''),
 ('kangaroo_rat', 'simm:kangaroo_rat/KratModel', 'Dipodomys sp.', 'other mammals', True, 'mammal', 'CC0', 'https://zenodo.org/records/5002592', ''),
 ('frog', 'mjc:frog', 'Phlyctimantis maculatus', 'frogs', True, 'frog', 'none shown', 'https://github.com/frogtronics/mujoco150_KM', 'left leg mirrored to the right; legacy MuJoCo 1.50 file patched (option/collision removed)'),
 ('ostrich', 'ostrich_hutchinson/Models_and_Motion/Ostrich_Run_Rigid_Tendon.osim', 'Struthio camelus', 'birds', True, 'archosaur', 'CC0', 'https://zenodo.org/records/4953932', ''),
 ('emu', 'emu/Models and code/Models and code/Models/Dromaius_model_v4_intermed.osim', 'Dromaius novaehollandiae', 'birds', True, 'functional', 'CC-BY-NC (SimTK label)', 'https://simtk.org/projects/emily_project', 'functional muscle groups'),
 ('tinamou', 'tinamou/S1_model/DDT09_Tinamou_Model.osim', 'Eudromia elegans', 'birds', True, 'archosaur', 'CC-BY (article)', 'https://doi.org/10.1371/journal.pcbi.1008843', ''),
 ('guinea_fowl', 'guinea_fowl/GuineaFowl2020a/GuineaFowl2020a/GuineaFowl2019V2_4.0.osim', 'Numida meleagris', 'birds', True, 'archosaur', 'CC-BY-4.0 (SimTK label)', 'https://simtk.org/projects/guineafowl', ''),
 ('chicken', 'archosaurs13/Allen_OpenSim/Allen et al 2021 OpenSim/Gallus/Gallus_J3 jrh.osim', 'Gallus gallus', 'birds', True, 'archosaur', 'CC-BY-4.0', 'https://doi.org/10.6084/m9.figshare.12776084', ''),
 ('pheasant', 'archosaurs13/Allen_OpenSim/Allen et al 2021 OpenSim/Phasianus/Phasianus_J2_JRH.osim', 'Phasianus colchicus', 'birds', True, 'archosaur', 'CC-BY-4.0', 'https://doi.org/10.6084/m9.figshare.12776084', ''),
 ('alligator', 'alligator/osim_analysis/osim_analysis_ver3/osim/Alligator_hind_al05_scaled.osim', 'Alligator mississippiensis', 'crocodiles', True, 'alligator2025', 'CC-BY-4.0', 'https://doi.org/10.6084/m9.figshare.28485011', ''),
 ('crocodile', 'archosaurs13/Allen_OpenSim/Allen et al 2021 OpenSim/Crocodylus/Croc_J2 - initial wrapJRHnew.osim', 'Crocodylus niloticus', 'crocodiles', True, 'archosaur', 'CC-BY-4.0', 'https://doi.org/10.6084/m9.figshare.12776084', ''),
 ('gracilisuchus', 'gracilisuchus/Gracilisuchus/Gracilisuchus_FINAL_April2025.osim', 'Gracilisuchus stipanicicorum', 'extinct', False, 'archosaur', 'CC-BY-4.0', 'https://doi.org/10.6084/m9.figshare.28695902', 'reconstruction'),
 ('riojasuchus', 'riojasuchus/Riojasuchus/Riojasuchus_2024_FINALJAnat.osim', 'Riojasuchus tenuisceps', 'extinct', False, 'archosaur', 'CC-BY-4.0', 'https://doi.org/10.6084/m9.figshare.25921495', 'reconstruction'),
 ('marasuchus', 'lagosuchus/Marasuchus_2024v4model/Marasuchus_2024v4.osim', 'Marasuchus lilloensis', 'extinct', False, 'archosaur', 'CC-BY-4.0', 'https://doi.org/10.6084/m9.figshare.25955887', 'reconstruction'),
 ('coelophysis', 'coelophysis/OpenSim_Model_Files/Coelophysis_variant_1.osim', 'Coelophysis bauri', 'extinct', False, 'archosaur', 'CC0', 'https://zenodo.org/records/4012230', 'reconstruction'),
]
for g, f in [('allosaurus', 'Allosaurus/allo_J36_Rleg2.osim'), ('archaeopteryx', 'Archaeopteryx/Archo_J5 initial wrapJRHnew.osim'), ('dilophosaurus', 'Dilophosaurus/dilo_J21-JRHnew.osim'),
             ('lesothosaurus', 'Lesothosaurus/Lesotho_J3_jrh.osim'), ('microraptor', 'Microraptor/Micro_J8_JRH.osim'), ('plateosaurus', 'Plateosaurus/Plateo_J3_JRH.osim'),
             ('tyrannosaurus', 'Tyrannosaurus/trex J42-1legJRH2020.osim'), ('velociraptor', 'Velociraptor/veloc_J13jrh.osim')]:
    BODIES.append((g, 'archosaurs13/Allen_OpenSim/Allen et al 2021 OpenSim/' + f, g.capitalize(), 'extinct', False, 'archosaur', 'CC-BY-4.0', 'https://doi.org/10.6084/m9.figshare.12776084', 'reconstruction'))

LEFT = re.compile(r'(^|_)(l|L)(_|$)|left|Left|_l\d*$|^L[A-Z]', re.U)
LABELS = [('shank', r'tibiotars'), ('toes', r'toe|digit|phal|pes_?d|mtp|claw|ungu|hallux'), ('foot', r'foot|pes|meta|tmet|tarsometa|hock|calc|talus|tars|midfoot|cannon'),
          ('patella', r'patel'), ('femur', r'femur|thigh|upper_leg'), ('shank', r'tib|shank|crus|lower_leg|leg|fib|tibiotarsus|gaskin'),
          ('pelvis', r'pelv|hip|ilium|isch|pubis|sacr|body|torso|trunk|spine|lumbar|back|abdomen|tail|caud')]
def label(b):
    for l, p in LABELS:
        if re.search(p, b, re.I): return l
    return 'other'

# ---------------------------------------------------------------- functions
def func(el):
    """Return f(x) for an OpenSim function element (or identity if none)."""
    if el is None: return lambda x: x
    for c in el.iter():
        t = c.tag
        if t == 'Constant': v = float((c.findtext('value') or '0').split()[0]); return lambda x: v
        if t == 'LinearFunction': a, b = nums(c.findtext('coefficients'))[:2]; return lambda x: a * x + b
        if t in ('SimmSpline', 'NaturalCubicSpline', 'GCVSpline', 'natCubicSpline'):
            xs, ys = nums(c.findtext('x')), nums(c.findtext('y'))
            if len(xs) < 2: return lambda x: float(ys[0])
            s = CubicSpline(xs, ys, bc_type='natural', extrapolate=True); return lambda x: float(s(x))
        if t == 'PiecewiseLinearFunction':
            xs, ys = nums(c.findtext('x')), nums(c.findtext('y')); return lambda x: float(np.interp(x, xs, ys))
        if t == 'PolynomialFunction':
            k = nums(c.findtext('coefficients')); return lambda x: float(np.polyval(k, x))
        if t == 'MultiplierFunction':
            inner = func(c.find('function')); s = float(c.findtext('scale') or 1); return lambda x: s * inner(x)
    return lambda x: x

def T(R=None, t=None):
    M = np.eye(4)
    if R is not None: M[:3, :3] = R
    if t is not None: M[:3, 3] = t
    return M
def euler(v): return Rot.from_euler('XYZ', v).as_matrix() if v is not None else np.eye(3)
def axrot(axis, a):
    n = np.linalg.norm(axis); return Rot.from_rotvec(axis / n * a).as_matrix() if n > 0 else np.eye(3)

# ---------------------------------------------------------------- OpenSim
def parse(p):
    s = p.read_text(errors='replace'); s = re.sub(r'(</?\w+)::', r'\1_', s)
    return ET.fromstring(re.sub(r'^\s*<\?xml[^>]*\?>', '', s))

def osim(path):
    t = parse(path); ver = int(t.get('Version') or 0)
    coords = {}
    for c in t.iter('Coordinate'):
        n = c.get('name'); r = nums(c.findtext('range')); d = nums(c.findtext('default_value'))
        coords[n] = dict(range=None if r is None else r[:2].tolist(), default=float(d[0]) if d is not None else 0.0,
                         locked=(c.findtext('locked') or '').strip() == 'true')
    q = {n: c['default'] for n, c in coords.items()}
    joints = []   # (name, parent, child, X_pf (parent->joint frame), X_cf (child->joint frame), J(q) function, type, dof list)
    def spatial(jel):
        axes = []
        tas = [x for x in jel.iter('TransformAxis')]
        for i, ta in enumerate(tas):
            nm = ta.get('name') or ''; rot = (ta.findtext('is_rotation') or '').strip()
            isrot = rot == 'true' if rot else (nm.startswith('rotation') or re.match(r'^r\d', nm) is not None)
            cs = (ta.findtext('coordinates') or ta.findtext('coordinate') or '').split()
            ax = nums(ta.findtext('axis')); f = func(ta.find('function'))
            if ta.find('function') is None:   # v3 has the function as a direct child of a known type
                for c in ta:
                    if c.tag in ('Constant', 'LinearFunction', 'SimmSpline', 'NaturalCubicSpline', 'MultiplierFunction', 'PiecewiseLinearFunction', 'GCVSpline', 'PolynomialFunction'):
                        f = func(c)
            axes.append((isrot, ax, cs, f, nm))
        def J(q):
            R = np.eye(3); tr = np.zeros(3)
            for isrot, ax, cs, f, _ in axes:
                if ax is None: continue
                x = q.get(cs[0], 0.0) if cs else 0.0
                v = f(x) if cs else f(0.0)
                if isrot: R = R @ axrot(ax, v)
                else: tr = tr + ax / max(np.linalg.norm(ax), 1e-12) * v
            return T(R, tr)
        dofs = [dict(coordinate=cs[0], rotation=isrot, axis=ax.tolist()) for isrot, ax, cs, f, nm in axes if cs and ax is not None]
        return J, dofs
    def jfunc(jel):
        tag = jel.tag
        if tag == 'CustomJoint': return spatial(jel)
        if tag == 'PinJoint':
            cs = [c.get('name') for c in jel.iter('Coordinate')]
            return (lambda q, cs=cs: T(axrot(np.array([0, 0, 1.]), q.get(cs[0], 0.0) if cs else 0.0))), [dict(coordinate=cs[0], rotation=True, axis=[0, 0, 1])] if cs else []
        return (lambda q: np.eye(4)), []
    if ver >= 40000:
        bodies = {b.get('name') for b in t.iter('Body')} | {'ground'}
        for jel in [j for js in t.iter('JointSet') for o in js.findall('objects') for j in o]:
            frames = {}
            for f in jel.findall('frames/PhysicalOffsetFrame'):
                frames[f.get('name')] = ((f.findtext('socket_parent') or f.findtext('socket_parent_frame') or '').strip().split('/')[-1],
                                         T(euler(nums(f.findtext('orientation'))), nums(f.findtext('translation')) if f.findtext('translation') else np.zeros(3)))
            def side(s):
                n = (jel.findtext(s) or '').strip().split('/')[-1]
                return frames.get(n, (n, np.eye(4)))
            (pb, Xp), (cb, Xc) = side('socket_parent_frame'), side('socket_child_frame')
            J, dofs = jfunc(jel); joints.append((jel.get('name'), pb, cb, Xp, Xc, J, jel.tag, dofs))
    else:
        bodies = {b.get('name') for b in t.iter('Body')}
        for b in t.iter('Body'):
            j = b.find('Joint')
            if j is None or len(j) == 0: continue
            jel = j[0]; pb = (jel.findtext('parent_body') or '').strip()
            if not pb: continue
            Xp = T(euler(nums(jel.findtext('orientation_in_parent'))), nums(jel.findtext('location_in_parent')))
            Xc = T(euler(nums(jel.findtext('orientation'))), nums(jel.findtext('location')))
            J, dofs = jfunc(jel); joints.append((jel.get('name'), pb, b.get('name'), Xp, Xc, J, jel.tag, dofs))
    W = {'ground': np.eye(4)}; parent = {}
    for b in bodies:
        if b not in [j[2] for j in joints]: W.setdefault(b, np.eye(4))
    for _ in range(len(joints) + 2):
        for name, pb, cb, Xp, Xc, J, tag, dofs in joints:
            if pb in W and cb not in W:
                W[cb] = W[pb] @ Xp @ J(q) @ np.linalg.inv(Xc); parent[cb] = pb
    jout = []
    for name, pb, cb, Xp, Xc, J, tag, dofs in joints:
        if cb not in W or pb not in W: continue
        F = W[pb] @ Xp   # joint frame in world, at rest (rotation axes below are in this frame, the first one exactly)
        jout.append(dict(name=name, parent=pb, child=cb, type=tag, origin=(W[cb] @ Xc)[:3, 3].tolist(),
                         dofs=[dict(d, axis_world=(F[:3, :3] @ np.array(d['axis'])).tolist(), **{k: coords.get(d['coordinate'], {}).get(k) for k in ('range', 'default', 'locked')}) for d in dofs]))
    geo = A.body_meshes(t)
    mus = []
    for m in t.iter():
        if 'Muscle' not in m.tag or m.tag.endswith(('Set', 'Point', 'Wrap')): continue
        gp = m.find('GeometryPath')
        if gp is None: gp = m if (m.find('PathPointSet') is not None or m.find('MusclePointSet') is not None) else None
        if gp is None: continue
        pts = []
        for x in gp.iter():
            if x.tag not in ('PathPoint', 'ConditionalPathPoint', 'MovingPathPoint', 'MusclePoint', 'MuscleViaPoint', 'MovingMusclePoint'): continue
            b = (x.findtext('body') or x.findtext('socket_parent_frame') or '').strip().split('/')[-1]; loc = nums(x.findtext('location'))
            if loc is None or b not in W: continue
            pts.append(dict(bone=b, local=loc.tolist(), world=(W[b] @ np.r_[loc, 1])[:3].tolist(), conditional=x.tag != 'PathPoint' and x.tag != 'MusclePoint'))
        if len(pts) < 2: continue
        g = lambda k: (float(m.findtext(k).split()[0]) if m.findtext(k) and m.findtext(k).split() else None)
        wraps = [w.findtext('wrap_object') or w.findtext('wrapobject') for w in m.iter() if w.tag in ('PathWrap', 'MuscleWrap')]
        mus.append(dict(name=m.get('name'), path=pts, max_force=g('max_isometric_force'), optimal_fiber_length=g('optimal_fiber_length'),
                        tendon_slack_length=g('tendon_slack_length'), pennation=g('pennation_angle_at_optimal') or g('pennation_angle'), wraps=[w.strip() for w in wraps if w]))
    meshes = collections.defaultdict(list)
    disk = {}
    for qq in list(path.parent.parent.rglob('*')) + list(path.parent.rglob('*')):
        if qq.is_file(): disk[qq.name.lower()] = qq
    for b, L in geo.items():
        if b not in W: continue
        for f, s, rot, tra in L:
            p = disk.get(pathlib.PurePath(f.replace('\\', '/')).name.lower())
            if p is None: continue
            try: v, fa = A.load(p)
            except Exception: continue
            v = (v * s) @ rot.T + tra; v = v @ W[b][:3, :3].T + W[b][:3, 3]; meshes[b].append((v, fa))
    return dict(bodies=sorted(W), parent=parent, joints=jout, muscles=mus, meshes=meshes, world={b: W[b].tolist() for b in W})

# ---------------------------------------------------------------- MuJoCo
def mjc(path, side_rx):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(path)); d = mujoco.MjData(m); mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_tendon(m, d)
    nm = lambda o, i: mujoco.mj_id2name(m, o, i) or ''
    bodies = [nm(mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
    parent = {bodies[i]: bodies[m.body_parentid[i]] for i in range(1, m.nbody)}
    joints = []
    for j in range(m.njnt):
        b = bodies[m.jnt_bodyid[j]]
        joints.append(dict(name=nm(mujoco.mjtObj.mjOBJ_JOINT, j), parent=parent.get(b), child=b, type=['free', 'ball', 'slide', 'hinge'][m.jnt_type[j]],
                           origin=d.xanchor[j].tolist(), dofs=[dict(coordinate=nm(mujoco.mjtObj.mjOBJ_JOINT, j), rotation=bool(m.jnt_type[j] == 3), axis=m.jnt_axis[j].tolist(),
                           axis_world=d.xaxis[j].tolist(), range=m.jnt_range[j].tolist() if m.jnt_limited[j] else None, default=float(m.qpos0[m.jnt_qposadr[j]]), locked=False)]))
    F = {}
    for a in range(m.nu):
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON:
            g = m.actuator_gainprm[a]; F[m.actuator_trnid[a, 0]] = float(g[2]) if g[2] > 0 else None
    mus = []
    for i in range(m.ntendon):
        n = nm(mujoco.mjtObj.mjOBJ_TENDON, i)
        if not re.search(side_rx, n): continue
        pts = []
        for k in range(m.tendon_adr[i], m.tendon_adr[i] + m.tendon_num[i]):
            if m.wrap_type[k] != mujoco.mjtWrap.mjWRAP_SITE: continue
            s = m.wrap_objid[k]; b = bodies[m.site_bodyid[s]]
            pts.append(dict(bone=b, local=m.site_pos[s].tolist(), world=d.site_xpos[s].tolist(), conditional=False))
        if len(pts) >= 2: mus.append(dict(name=n, path=pts, max_force=F.get(i), optimal_fiber_length=None, tendon_slack_length=None, pennation=None, wraps=[]))
    meshes = collections.defaultdict(list)
    for gi in range(m.ngeom):
        if m.geom_type[gi] != mujoco.mjtGeom.mjGEOM_MESH: continue
        mi = m.geom_dataid[gi]; a, n = m.mesh_vertadr[mi], m.mesh_vertnum[mi]; fa, fn = m.mesh_faceadr[mi], m.mesh_facenum[mi]
        v = m.mesh_vert[a:a + n] @ d.geom_xmat[gi].reshape(3, 3).T + d.geom_xpos[gi]
        meshes[bodies[m.geom_bodyid[gi]]].append((v.copy(), m.mesh_face[fa:fa + fn].copy()))
    W = {bodies[i]: T(d.xmat[i].reshape(3, 3), d.xpos[i]).tolist() for i in range(m.nbody)}
    return dict(bodies=bodies, parent=parent, joints=joints, muscles=mus, meshes=meshes, world=W)

# ---------------------------------------------------------------- SIMM (.jnt + .msl), units in the files are mm here
def simm(folder, unit=0.001):
    jnt = next(folder.glob('*.jnt')).read_text(errors='replace'); msl = next(folder.glob('*.msl')).read_text(errors='replace')
    fns = {}
    for name, body in re.findall(r'(?s)begin(?:function|natural_cubic|gcv_spline|linear_function)\s+(\S+)(.*?)end(?:function|natural_cubic|gcv_spline|linear_function)', jnt):
        xy = np.array(re.findall(r'\(\s*([-\d.eE]+)\s*,\s*([-\d.eE]+)\s*\)', body), float)
        if len(xy) >= 2: fns[name] = CubicSpline(xy[:, 0], xy[:, 1], bc_type='natural') if len(xy) > 2 else (lambda x, xy=xy: np.interp(x, xy[:, 0], xy[:, 1]))
    gcs = {}
    for name, body in re.findall(r'(?s)begingencoord\s+(\S+)(.*?)endgencoord', jnt):
        r = re.search(r'range\s+([-\d.]+)\s+([-\d.]+)', body); dflt = re.search(r'default_value\s+([-\d.]+)', body)
        gcs[name] = dict(range=[float(r.group(1)), float(r.group(2))] if r else None, default=float(dflt.group(1)) if dflt else 0.0)
    joints = []
    for name, body in re.findall(r'(?s)beginjoint\s+(\S+)(.*?)endjoint', jnt):
        seg = re.search(r'segments\s+(\S+)\s+(\S+)', body).group(1, 2); order = re.search(r'order\s+(.+)', body).group(1).split()
        ax = {k: np.array(re.search(rf'{k}\s+([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)', body).groups(), float) for k in ('axis1', 'axis2', 'axis3')}
        dof = {}
        for k in ('tx', 'ty', 'tz', 'r1', 'r2', 'r3'):
            mm = re.search(rf'(?m)^\s*{k}\s+(constant\s+([-\d.eE]+)|function\s+(\S+)\((\S+)\))', body)
            dof[k] = ('c', float(mm.group(2))) if mm and mm.group(2) else ('f', mm.group(3), mm.group(4)) if mm else ('c', 0.0)
        joints.append((name, seg, order, ax, dof))
    def val(dd):
        if dd[0] == 'c': return dd[1]
        x = gcs.get(dd[2], {}).get('default', 0.0); f = fns.get(dd[1]); return float(f(x)) if f is not None else x
    W = {'ground': np.eye(4)}; parent = {}; jout = []
    for _ in range(len(joints) + 2):
        for name, (pb, cb), order, ax, dof in joints:
            if pb in W and cb not in W:
                M = np.eye(4)
                for o in order:
                    if o == 't': M = M @ T(np.eye(3), np.array([val(dof['tx']), val(dof['ty']), val(dof['tz'])]) * unit)
                    else:
                        i = o[1]; d = dof['r' + i]; ang = math.radians(val(d)); M = M @ T(axrot(ax['axis' + i], ang))
                W[cb] = W[pb] @ M; parent[cb] = pb
                jout.append(dict(name=name, parent=pb, child=cb, type='SimmJoint', origin=W[cb][:3, 3].tolist(),
                                 dofs=[dict(coordinate=dof['r' + i][2], rotation=True, axis=ax['axis' + i].tolist(), axis_world=(W[pb][:3, :3] @ ax['axis' + i]).tolist(),
                                            range=None if gcs.get(dof['r' + i][2], {}).get('range') is None else [math.radians(x) for x in gcs[dof['r' + i][2]]['range']],
                                            default=math.radians(gcs.get(dof['r' + i][2], {}).get('default', 0.0)), locked=False) for i in '123' if dof['r' + i][0] == 'f']))
    meshes = collections.defaultdict(list)
    files = {f.name.lower(): f for f in folder.rglob('*') if f.is_file()}
    for name, body in re.findall(r'(?s)beginsegment\s+(\S+)(.*?)endsegment', jnt):
        for f in re.findall(r'(?m)^\s*bone\d*\s+(\S+)', body):
            p = files.get(f.lower())
            if p is not None and name in W:
                v, fa = A.load(p); v = v * unit; meshes[name].append((v @ W[name][:3, :3].T + W[name][:3, 3], fa))
    mus = []
    for name, body in re.findall(r'(?s)beginmuscle\s+(\S+)(.*?)endmuscle', msl):
        pts = []
        for x, y, z, seg, rest in re.findall(r'(?m)^\s*([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)\s+segment\s+(\S+)(.*)$', body):
            loc = np.array([x, y, z], float) * unit
            if seg in W: pts.append(dict(bone=seg, local=loc.tolist(), world=(W[seg] @ np.r_[loc, 1])[:3].tolist(), conditional='range' in rest))
        if len(pts) < 2: continue
        f = re.search(r'max_force\s+([-\d.eE]+)', body); ofl = re.search(r'optimal_fiber_length\s+([-\d.eE]+)', body); tsl = re.search(r'tendon_slack_length\s+([-\d.eE]+)', body)
        mus.append(dict(name=name, path=pts, max_force=float(f.group(1)) if f else None, optimal_fiber_length=float(ofl.group(1)) * unit if ofl else None,
                        tendon_slack_length=float(tsl.group(1)) * unit if tsl else None, pennation=None, wraps=[]))
    return dict(bodies=sorted(W), parent=parent, joints=jout, muscles=mus, meshes=meshes, world={b: W[b].tolist() for b in W})

def mirror_frog(M):
    """The frog model carries muscles on its left leg only; the plane x = 0 is its midline. Mirror the left leg to the right, drop the muscle-free copy."""
    drop = {'FemurR', 'TibFibR', 'TarsalsR'}; ren = lambda b: {'FemurL': 'FemurR', 'TibFibL': 'TibFibR', 'TarsalsL': 'TarsalsR'}.get(b, b)
    S = np.diag([-1., 1, 1]); mir = lambda p: (S @ np.asarray(p)).tolist()
    M['bodies'] = [ren(b) for b in M['bodies'] if b not in drop]
    M['parent'] = {ren(c): ren(p) for c, p in M['parent'].items() if c not in drop}
    M['joints'] = [dict(j, child=ren(j['child']), parent=ren(j['parent']) if j['parent'] else None, origin=mir(j['origin']),
                        dofs=[dict(d, axis_world=(-S @ np.asarray(d['axis_world'])).tolist()) for d in j['dofs']]) for j in M['joints'] if j['child'] not in drop]
    for m in M['muscles']:
        m['name'] = re.sub(r'^t_left_', '', m['name']) + '_r'
        for p in m['path']: p['bone'] = ren(p['bone']); p['world'] = mir(p['world'])
    M['meshes'] = {ren(b): [((S @ v.T).T, f[:, ::-1]) for v, f in L] for b, L in M['meshes'].items() if b not in drop}
    W = {}
    for b, w in M['world'].items():
        if b in drop: continue
        w = np.array(w); w[:3, :3] = S @ w[:3, :3] @ S; w[:3, 3] = S @ w[:3, 3]; W[ren(b)] = w.tolist()
    M['world'] = W; return M

# ---------------------------------------------------------------- keep the right hind leg
def right_leg(M, sp):
    par = M['parent']; kids = collections.defaultdict(list)
    for c, p in par.items(): kids[p].append(c)
    sided = lambda b: LEFT.search(b) is not None
    fem = [b for b in M['bodies'] if label(b) == 'femur' and not sided(b)]
    if sp == 'horse': fem = [b for b in fem if re.search(r'hind|pelvic|femur', b, re.I)] or fem
    if not fem: raise ValueError('no right femur among ' + ', '.join(M['bodies']))
    top = [b for b in fem if label(par.get(b, '')) != 'femur'] or fem   # most proximal thigh body
    fem = sorted(top, key=lambda b: (not re.search(r'(_r$|^r_|R$|_R_|right)', b, re.I), len(b)))[0]
    leg = set(); st = [fem]
    while st:
        b = st.pop(); leg.add(b); st += kids.get(b, [])
    keep = [m for m in M['muscles'] if any(p['bone'] in leg for p in m['path']) and not any(sided(p['bone']) and p['bone'] not in leg for p in m['path'])
            and not re.search(r'(^|_)(l|L)_|_l$|_L$|_left', m['name'])]
    used = {p['bone'] for m in keep for p in m['path']}
    pel = par.get(fem); chain = set()
    b = pel
    while b and b != 'ground' and b in M['bodies']: chain.add(b); b = par.get(b)
    bones = sorted(leg | used | ({pel} if pel else set()))
    return fem, bones, keep

def write(id_, meta, M):
    sp, rel = meta[2], meta[1]
    fem, bones, keep = right_leg(M, id_)
    d = OUT / id_; (d / 'bones').mkdir(parents=True, exist_ok=True)
    for f in (d / 'bones').glob('*.ply'): f.unlink()
    bone_rows = []
    for b in bones:
        L = M['meshes'].get(b, [])
        if L:
            V = np.vstack([v for v, f in L]); Fc = []; o = 0
            for v, f in L: Fc.append(f + o); o += len(v)
            Fc = np.vstack(Fc) if Fc else np.zeros((0, 3), int)
            fn = re.sub(r'[^\w.-]', '_', b) + '.ply'
            trimesh.Trimesh(V, Fc, process=False).export(d / 'bones' / fn)
        bone_rows.append(dict(name=b, label=label(b), parent=M['parent'].get(b), mesh=('bones/' + re.sub(r'[^\w.-]', '_', b) + '.ply') if L else None,
                              frame=M['world'].get(b)))
    fam = meta[5]; mrows = []
    if id_ == 'tinamou':   # tinamou lists the left side with a leading 'l'
        names = {m['name'] for m in keep}; keep = [m for m in keep if not (m['name'][:1] == 'l' and m['name'][1:] in names)]
    for m in keep:
        rec, conf, note = record_for(fam, m['name'])
        mrows.append(dict(m, record=rec, record_confidence=conf, record_note=note))
    jt = [j for j in M['joints'] if j['child'] in bones]
    leg = dict(id=id_, species=sp, group=meta[3], living=meta[4], reconstruction='reconstruction' in meta[8], functional_groups=fam == 'functional',
               licence=meta[6], source=meta[7], file=rel, note=meta[8], units='m', side='right', pose='model default',
               bones=bone_rows, joints=jt, muscles=mrows)
    (d / 'leg.json').write_text(json.dumps(leg))
    return leg

def main():
    index = []
    for meta in BODIES:
        id_, rel = meta[0], meta[1]
        try:
            if rel == 'mjc:frog': M = mirror_frog(mjc(X / 'frog_model' / 'Kassina.xml', r'^t_left_'))
            elif rel.startswith('mjc:'): M = mjc(G / rel[4:], r'(_r|_R|_R\d|_R\(\d\))(_tendon)?$')
            elif rel.startswith('simm:'): M = simm(X / rel[5:])
            else: M = osim(X / rel)
            leg = write(id_, meta, M)
        except Exception as e:
            import traceback; traceback.print_exc(); print('FAILED', id_, e); continue
        n = len(leg['muscles']); rec = sum(m['record'] is not None for m in leg['muscles'])
        unk = sorted({m['name'] for m in leg['muscles'] if m['record'] is None})
        print(f"{id_:15s} bones {len(leg['bones']):2d} (with mesh {sum(b['mesh'] is not None for b in leg['bones']):2d}) joints {len(leg['joints']):2d} muscles {n:3d} mapped {rec:3d}  unmapped: {' '.join(unk)[:150]}")
        index.append(dict(id=id_, species=leg['species'], group=leg['group'], living=leg['living'], reconstruction=leg['reconstruction'],
                          functional_groups=leg['functional_groups'], muscles=n, mapped=rec, licence=leg['licence'], source=leg['source']))
    (OUT / 'index.json').write_text(json.dumps(index, indent=1)); print(len(index), 'legs written')

if __name__ == '__main__': main()
