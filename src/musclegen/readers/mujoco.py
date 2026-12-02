import collections
import re
from pathlib import Path

import mujoco

from ..geometry import transform
from ..leg import Dof, Joint, Model, Muscle, PathPoint

JOINT_TYPES = ["free", "ball", "slide", "hinge"]


def name(model: mujoco.MjModel, kind: mujoco.mjtObj, index: int) -> str:
    return mujoco.mj_id2name(model, kind, index) or ""


def read(path: Path, tendon_side: str) -> Model:
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_tendon(m, d)
    bodies = [name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
    parent = {bodies[i]: bodies[m.body_parentid[i]] for i in range(1, m.nbody)}
    joints = []
    for j in range(m.njnt):
        body = bodies[m.jnt_bodyid[j]]
        joint_name = name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        dof = Dof(
            coordinate=joint_name,
            rotation=bool(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE),
            axis=m.jnt_axis[j].tolist(),
            axis_world=d.xaxis[j].tolist(),
            range=m.jnt_range[j].tolist() if m.jnt_limited[j] else None,
            default=float(m.qpos0[m.jnt_qposadr[j]]),
            locked=False,
        )
        joints.append(
            Joint(joint_name, parent.get(body), body, JOINT_TYPES[m.jnt_type[j]], d.xanchor[j].tolist(), [dof])
        )
    forces = {}
    for a in range(m.nu):
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON:
            gain = m.actuator_gainprm[a]
            forces[m.actuator_trnid[a, 0]] = float(gain[2]) if gain[2] > 0 else None
    muscles = []
    for i in range(m.ntendon):
        tendon = name(m, mujoco.mjtObj.mjOBJ_TENDON, i)
        if not re.search(tendon_side, tendon):
            continue
        points = []
        for k in range(m.tendon_adr[i], m.tendon_adr[i] + m.tendon_num[i]):
            if m.wrap_type[k] != mujoco.mjtWrap.mjWRAP_SITE:
                continue
            site = m.wrap_objid[k]
            points.append(
                PathPoint(bodies[m.site_bodyid[site]], m.site_pos[site].tolist(), d.site_xpos[site].tolist(), False)
            )
        if len(points) >= 2:
            muscles.append(Muscle(name=tendon, path=points, max_force=forces.get(i)))
    meshes = collections.defaultdict(list)
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = m.geom_dataid[g]
        v0, nv = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        f0, nf = m.mesh_faceadr[mesh], m.mesh_facenum[mesh]
        vertices = m.mesh_vert[v0 : v0 + nv] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        meshes[bodies[m.geom_bodyid[g]]].append((vertices.copy(), m.mesh_face[f0 : f0 + nf].copy()))
    world = {bodies[i]: transform(d.xmat[i].reshape(3, 3), d.xpos[i]) for i in range(m.nbody)}
    return Model(bodies, parent, joints, muscles, dict(meshes), world)
