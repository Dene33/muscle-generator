from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HIP = dict(hip_flexion=0.3, hip_adduction=0.1, hip_tx=0.02)
KNEE = -0.5
PELVIS_AT, PELVIS_TURN = (0, 1, 0), (0, 0, 0.2)
HIP_PARENT_AT, HIP_PARENT_TURN, HIP_CHILD_AT = (0.1, -0.05, 0.08), (0.1, 0, 0), (0, 0.2, 0)
KNEE_PARENT_AT, KNEE_CHILD_AT = (0, -0.2, 0), (0, 0.18, 0)
POINTS = [("pelvis", (0.02, 0.01, 0)), ("femur_r", (0.01, 0.1, 0)), ("tibia_r", (0, 0.15, 0.01))]
CUBE = (
    "v 0 0 0\nv 0.02 0 0\nv 0 0.3 0\nv 0.02 0.3 0\nv 0 0 0.02\nv 0.02 0 0.02\nv 0 0.3 0.02\nv 0.02 0.3 0.02\n"
    + "".join(
        f"f {a} {b} {c}\n"
        for a, b, c in [
            (1, 3, 2),
            (2, 3, 4),
            (5, 6, 7),
            (6, 8, 7),
            (1, 2, 5),
            (2, 6, 5),
            (3, 7, 4),
            (4, 7, 8),
            (1, 5, 3),
            (3, 5, 7),
            (2, 4, 6),
            (4, 8, 6),
        ]
    )
)


def frame(at=(0, 0, 0), turn=(0, 0, 0)) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("XYZ", turn).as_matrix()
    m[:3, 3] = at
    return m


def rot(axis: str, angle: float) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = Rotation.from_rotvec(
        np.array({"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}[axis]) * angle
    ).as_matrix()
    return m


def expected_world() -> dict[str, np.ndarray]:
    pelvis = frame(PELVIS_AT, PELVIS_TURN)
    hip = rot("z", HIP["hip_flexion"]) @ rot("x", HIP["hip_adduction"])
    hip[:3, 3] = [HIP["hip_tx"], 0, 0]
    femur = pelvis @ frame(HIP_PARENT_AT, HIP_PARENT_TURN) @ hip @ np.linalg.inv(frame(HIP_CHILD_AT))
    tibia = femur @ frame(KNEE_PARENT_AT) @ rot("z", KNEE) @ np.linalg.inv(frame(KNEE_CHILD_AT))
    return {"pelvis": pelvis, "femur_r": femur, "tibia_r": tibia}


def v(values) -> str:
    return " ".join(str(x) for x in values)


def coordinate(name: str, default: float) -> str:
    return f"<Coordinate name='{name}'><default_value>{default}</default_value><range>-1 1</range><locked>false</locked></Coordinate>"


def hip_axes(style: str) -> str:
    def axis(name, coord, ax, rotation, fn):
        if style == "v16":
            return f"<TransformAxis name='{name}'><function/><coordinate> {coord} </coordinate><is_rotation> {rotation} </is_rotation><axis>{ax}</axis></TransformAxis>"
        if style == "v3":
            return f"<TransformAxis name='{name}'><function>{fn}</function><coordinates>{coord}</coordinates><axis>{ax}</axis></TransformAxis>"
        return f"<TransformAxis name='{name}'><coordinates>{coord}</coordinates><axis>{ax}</axis>{fn.replace('>', ' name="function">', 1)}</TransformAxis>"

    linear = "<LinearFunction><coefficients>1 0</coefficients></LinearFunction>"
    return (
        axis("rotation1", "hip_flexion", "0 0 1", "true", linear)
        + axis("rotation2", "hip_adduction", "1 0 0", "true", linear)
        + axis("translation1", "hip_tx", "1 0 0", "false", linear)
    )


def knee_axis(style: str) -> str:
    spline = "natCubicSpline" if style == "v16" else "SimmSpline"
    fn = f"<{spline}><x>-1 0 1</x><y>-1 0 1</y></{spline}>"
    if style == "v16":
        return f"<TransformAxis name='r1'><function>{fn}</function><coordinate> knee_angle </coordinate><is_rotation> true </is_rotation><axis>0 0 1</axis></TransformAxis>"
    return f"<TransformAxis name='rotation1'><function>{fn}</function><coordinates>knee_angle</coordinates><axis>0 0 1</axis></TransformAxis>"


def legacy_body(name, parent, joint, kind, at_parent, turn_parent, at_child, coords, axes, geometry, style):
    axes_tag = "TransformAxisSet" if style == "v16" else "SpatialTransform"
    joint_xml = (
        f"<Joint><{kind} name='{joint}'><parent_body> {parent} </parent_body>"
        f"<location_in_parent>{v(at_parent)}</location_in_parent><orientation_in_parent>{v(turn_parent)}</orientation_in_parent>"
        f"<location>{v(at_child)}</location><orientation>0 0 0</orientation>"
        f"<CoordinateSet><objects>{coords}</objects></CoordinateSet><{axes_tag}><objects>{axes}</objects></{axes_tag}></{kind}></Joint>"
    )
    if style == "v16":
        visible = f"<VisibleObject><geometry_files> {geometry} </geometry_files><scale_factors>1 1 1</scale_factors></VisibleObject>"
    else:
        visible = f"<VisibleObject><GeometrySet><objects><DisplayGeometry><geometry_file>{geometry}</geometry_file></DisplayGeometry></objects></GeometrySet></VisibleObject>"
    return f"<Body name='{name}'>{joint_xml}{visible if geometry else ''}</Body>"


def legacy_points(style: str) -> str:
    point = "MusclePoint" if style == "v16" else "PathPoint"
    via = "MusclePoint" if style == "v16" else "ConditionalPathPoint"
    rows = [point, via, point]
    return "".join(
        f"<{tag}><location>{v(loc)}</location><body>{body}</body></{tag}>"
        for tag, (body, loc) in zip(rows, POINTS, strict=True)
    )


def write_legacy(folder: Path, style: str) -> Path:
    version = 10600 if style == "v16" else 30000
    hip_coords = "".join(coordinate(k, x) for k, x in HIP.items())
    bodies = (
        "<Body name='ground'/>"
        + legacy_body(
            "pelvis", "ground", "ground_pelvis", "WeldJoint", PELVIS_AT, PELVIS_TURN, (0, 0, 0), "", "", "", style
        )
        + legacy_body(
            "femur_r",
            "pelvis",
            "hip_r",
            "CustomJoint",
            HIP_PARENT_AT,
            HIP_PARENT_TURN,
            HIP_CHILD_AT,
            hip_coords,
            hip_axes(style),
            "femur.obj",
            style,
        )
        + legacy_body(
            "tibia_r",
            "femur_r",
            "knee_r",
            "CustomJoint",
            KNEE_PARENT_AT,
            (0, 0, 0),
            KNEE_CHILD_AT,
            coordinate("knee_angle", KNEE),
            knee_axis(style),
            "",
            style,
        )
    )
    if style == "v16":
        muscle = f"<Thelen2003Muscle name='glut_r'><MusclePointSet><objects>{legacy_points(style)}</objects></MusclePointSet><max_isometric_force>1000</max_isometric_force><optimal_fiber_length>0.1</optimal_fiber_length><tendon_slack_length>0.2</tendon_slack_length><pennation_angle>0.1</pennation_angle></Thelen2003Muscle>"
    else:
        muscle = f"<Thelen2003Muscle name='glut_r'><GeometryPath><PathPointSet><objects>{legacy_points(style)}</objects></PathPointSet><PathWrapSet><objects><PathWrap><wrap_object>hip_cyl</wrap_object></PathWrap></objects></PathWrapSet></GeometryPath><max_isometric_force>1000</max_isometric_force><optimal_fiber_length>0.1</optimal_fiber_length><tendon_slack_length>0.2</tendon_slack_length><pennation_angle>0.1</pennation_angle></Thelen2003Muscle>"
    xml = f"<?xml version='1.0'?><OpenSimDocument Version='{version}'><Model name='m'><BodySet><objects>{bodies}</objects></BodySet><ForceSet><objects>{muscle}</objects></ForceSet></Model></OpenSimDocument>"
    return write_model(folder, xml)


def offset(name, body, at, turn=(0, 0, 0)) -> str:
    return f"<PhysicalOffsetFrame name='{name}'><socket_parent>{body}</socket_parent><translation>{v(at)}</translation><orientation>{v(turn)}</orientation></PhysicalOffsetFrame>"


def joint4(kind, name, parent, child, parent_at, parent_turn, child_at, coords, body) -> str:
    frames = offset(f"{name}_p", parent, parent_at, parent_turn) + offset(f"{name}_c", child, child_at)
    return (
        f"<{kind} name='{name}'><socket_parent_frame>{name}_p</socket_parent_frame><socket_child_frame>{name}_c</socket_child_frame>"
        f"<coordinates>{coords}</coordinates><frames>{frames}</frames>{body}</{kind}>"
    )


def write_v4(folder: Path) -> Path:
    bodies = (
        "<Body name='pelvis'/>"
        "<Body name='femur_r'><attached_geometry><Mesh name='g'><mesh_file>femur.obj</mesh_file><scale_factors>1 1 1</scale_factors></Mesh></attached_geometry></Body>"
        "<Body name='tibia_r'/>"
    )
    hip_coords = "".join(coordinate(k, x) for k, x in HIP.items())
    joints = (
        joint4("WeldJoint", "ground_pelvis", "/ground", "/bodyset/pelvis", PELVIS_AT, PELVIS_TURN, (0, 0, 0), "", "")
        + joint4(
            "CustomJoint",
            "hip_r",
            "/bodyset/pelvis",
            "/bodyset/femur_r",
            HIP_PARENT_AT,
            HIP_PARENT_TURN,
            HIP_CHILD_AT,
            hip_coords,
            f"<SpatialTransform>{hip_axes('v4')}</SpatialTransform>",
        )
        + joint4(
            "PinJoint",
            "knee_r",
            "/bodyset/femur_r",
            "/bodyset/tibia_r",
            KNEE_PARENT_AT,
            (0, 0, 0),
            KNEE_CHILD_AT,
            coordinate("knee_angle", KNEE),
            "",
        )
    )
    tags = ["PathPoint", "ConditionalPathPoint", "PathPoint"]
    points = "".join(
        f"<{t} name='p{i}'><socket_parent_frame>/bodyset/{body}</socket_parent_frame><location>{v(loc)}</location></{t}>"
        for i, (t, (body, loc)) in enumerate(zip(tags, POINTS, strict=True))
    )
    muscle = f"<Millard2012EquilibriumMuscle name='glut_r'><GeometryPath><PathPointSet><objects>{points}</objects></PathPointSet></GeometryPath><max_isometric_force>1000</max_isometric_force><optimal_fiber_length>0.1</optimal_fiber_length><tendon_slack_length>0.2</tendon_slack_length><pennation_angle_at_optimal>0.1</pennation_angle_at_optimal></Millard2012EquilibriumMuscle>"
    xml = f"<OpenSimDocument Version='40000'><Model name='m'><BodySet><objects>{bodies}</objects></BodySet><JointSet><objects>{joints}</objects></JointSet><ForceSet><objects>{muscle}</objects></ForceSet></Model></OpenSimDocument>"
    return write_model(folder, xml)


def write_model(folder: Path, xml: str) -> Path:
    (folder / "Geometry").mkdir(parents=True, exist_ok=True)
    (folder / "Geometry" / "femur.obj").write_text(CUBE)
    path = folder / "model.osim"
    path.write_text(xml)
    return path


MJCF = """<mujoco>
  <compiler angle="radian"/>
  <asset><mesh name="box" vertex="0 0 0  0.02 0 0  0 -0.3 0  0 0 0.02"/></asset>
  <worldbody>
    <body name="pelvis" pos="0 0 1">
      <site name="s1" pos="0.02 0.01 0"/>
      <body name="femur_r" pos="0.1 0 -0.05">
        <joint name="hip_r" type="hinge" axis="0 0 1" range="-1 1" limited="true"/>
        <geom type="mesh" mesh="box"/>
        <site name="s2" pos="0.01 -0.1 0"/>
        <body name="tibia_r" pos="0 -0.4 0">
          <joint name="knee_r" type="hinge" axis="0 0 1" range="-2 0" limited="true"/>
          <geom type="capsule" size="0.01 0.1" pos="0 -0.1 0"/>
          <site name="s3" pos="0 -0.15 0.01"/>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="glut_r_tendon"><site site="s1"/><site site="s2"/><site site="s3"/></spatial>
    <spatial name="glut_l_tendon"><site site="s1"/><site site="s2"/></spatial>
  </tendon>
  <actuator><general name="a" tendon="glut_r_tendon" gainprm="0 0 500"/></actuator>
</mujoco>
"""

JNT = """beginsegment ground
endsegment
beginsegment pelvis
bone pelvis.asc
endsegment
beginsegment femur
endsegment
begingencoord hip_flexion
range -90 90
default_value 30
endgencoord
beginnatural_cubic f1
( -90 , -90 )
( 0 , 0 )
( 90 , 90 )
endnatural_cubic
beginjoint ground_pelvis
segments ground pelvis
order t r1 r2 r3
axis1 1 0 0
axis2 0 1 0
axis3 0 0 1
tx constant 0
ty constant 1000
tz constant 0
r1 constant 0
r2 constant 0
r3 constant 0
endjoint
beginjoint hip
segments pelvis femur
order t r3 r1 r2
axis1 1 0 0
axis2 0 1 0
axis3 0 0 1
tx constant 50
ty constant 0
tz constant 0
r1 constant 0
r2 constant 0
r3 function f1(hip_flexion)
endjoint
"""

MSL = """beginmuscle glut
-10 0 0 segment pelvis
0 -20 0 segment femur
0 -30 0 segment femur ranges 1 hip_flexion (0, 90)
max_force 100
optimal_fiber_length 50
tendon_slack_length 80
endmuscle
"""

ASC = "NORM_ASCII\n4 0\n-1 -1 -1 1 1 1\n0 0 0 0 0 1\n10 0 0 0 0 1\n0 10 0 0 0 1\n0 0 10 0 0 1\n"
