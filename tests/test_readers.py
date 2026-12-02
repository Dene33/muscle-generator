import numpy as np
import pytest
from models import ASC, HIP, JNT, KNEE, MJCF, MSL, POINTS, expected_world, write_legacy, write_v4
from scipy.spatial.transform import Rotation

from musclegen.readers import mujoco, opensim, simm
from musclegen.xmltools import parse


def osim(tmp_path, style):
    return write_v4(tmp_path) if style == "v4" else write_legacy(tmp_path, style)


@pytest.mark.parametrize("style", ["v16", "v3", "v4"])
def test_opensim_pose_matches_body_fixed_rotations(tmp_path, style):
    model = opensim.read(osim(tmp_path, style))
    for body, expected in expected_world().items():
        np.testing.assert_allclose(model.world[body], expected, atol=1e-12)
    assert model.parent == {"pelvis": "ground", "femur_r": "pelvis", "tibia_r": "femur_r"}


@pytest.mark.parametrize("style", ["v16", "v3", "v4"])
def test_opensim_joints_carry_coordinates(tmp_path, style):
    joints = {j.name: j for j in opensim.read(osim(tmp_path, style)).joints}
    hip = joints["hip_r"]
    assert [d.coordinate for d in hip.dofs] == list(HIP)
    assert [d.rotation for d in hip.dofs] == [True, True, False]
    assert [d.default for d in hip.dofs] == list(HIP.values())
    assert hip.dofs[0].range == [-1, 1] and hip.dofs[0].locked is False
    pelvis_frame = expected_world()["pelvis"] @ np.eye(4)
    hip_frame = pelvis_frame[:3, :3] @ Rotation.from_euler("XYZ", (0.1, 0, 0)).as_matrix()
    np.testing.assert_allclose(hip.dofs[0].axis_world, hip_frame @ [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(hip.origin, (expected_world()["femur_r"] @ [0, 0.2, 0, 1])[:3], atol=1e-12)
    assert joints["knee_r"].dofs[0].default == KNEE


@pytest.mark.parametrize("style", ["v16", "v3", "v4"])
def test_opensim_muscle_path_and_parameters(tmp_path, style):
    model = opensim.read(osim(tmp_path, style))
    (muscle,) = model.muscles
    world = expected_world()
    assert [p.bone for p in muscle.path] == [b for b, _ in POINTS]
    for point, (body, local) in zip(muscle.path, POINTS, strict=True):
        np.testing.assert_allclose(point.world, (world[body] @ np.r_[local, 1])[:3], atol=1e-12)
    assert [p.conditional for p in muscle.path] == [False, style != "v16", False]
    assert (muscle.max_force, muscle.optimal_fiber_length, muscle.tendon_slack_length, muscle.pennation) == (
        1000,
        0.1,
        0.2,
        0.1,
    )
    assert muscle.wraps == (["hip_cyl"] if style == "v3" else [])


@pytest.mark.parametrize("style", ["v16", "v3", "v4"])
def test_opensim_meshes_are_placed_in_world(tmp_path, style):
    model = opensim.read(osim(tmp_path, style))
    ((vertices, faces),) = model.meshes["femur_r"]
    assert faces.shape == (12, 3)
    np.testing.assert_allclose(vertices[0], expected_world()["femur_r"][:3, 3], atol=1e-12)


def test_opensim_functions():
    from defusedxml.ElementTree import fromstring

    def f(xml):
        return opensim.function(fromstring(f"<function>{xml}</function>"))

    assert f("<Constant><value>2.5</value></Constant>")(9) == 2.5
    assert f("<Constant/>")(9) == 0
    assert f("<LinearFunction><coefficients>2 1</coefficients></LinearFunction>")(3) == 7
    assert f("<PiecewiseLinearFunction><x>0 1</x><y>0 10</y></PiecewiseLinearFunction>")(0.25) == 2.5
    assert f("<PolynomialFunction><coefficients>1 0 0</coefficients></PolynomialFunction>")(3) == 9
    assert (
        f(
            "<MultiplierFunction><function><Constant><value>2</value></Constant></function><scale>3</scale></MultiplierFunction>"
        )(0)
        == 6
    )
    for spline in ("SimmSpline", "NaturalCubicSpline", "GCVSpline", "natCubicSpline"):
        assert f(f"<{spline}><x>0 1 2</x><y>0 1 4</y></{spline}>")(1) == pytest.approx(1)
        assert f(f"<{spline}><x>0</x><y>5</y></{spline}>")(1) == 5
    assert opensim.function(None)(4) == 4
    assert f("<Unknown/>")(4) == 4


def test_opensim_inventory(tmp_path):
    counts = opensim.inventory(write_v4(tmp_path))
    assert counts["muscles"] == 1 and counts["path_points"] == 3 and counts["meshes"] == counts["meshes_found"] == 1
    assert counts["free_coordinates"] == 4 and counts["version"] == "40000"


def test_parse_renames_scoped_tags(tmp_path):
    path = tmp_path / "x.osim"
    path.write_text("<?xml version='1.0'?><A><Force::Set><b>1</b></Force::Set></A>")
    assert parse(path).find("Force_Set/b").text == "1"


def test_parse_refuses_entities(tmp_path):
    path = tmp_path / "x.osim"
    path.write_text("<!DOCTYPE a [<!ENTITY e 'x'>]><a>&e;</a>")
    with pytest.raises(Exception, match=r"(?i)entit|forbidden"):
        parse(path)


def test_mujoco_reader(tmp_path):
    path = tmp_path / "m.xml"
    path.write_text(MJCF)
    model = mujoco.read(path, r"_r_tendon$")
    assert model.parent["femur_r"] == "pelvis" and model.parent["tibia_r"] == "femur_r"
    (muscle,) = model.muscles
    assert muscle.name == "glut_r_tendon" and muscle.max_force == 500
    np.testing.assert_allclose(muscle.path[0].world, [0.02, 0.01, 1])
    np.testing.assert_allclose(muscle.path[-1].world, [0.1, -0.55, 0.96])
    hip = next(j for j in model.joints if j.name == "hip_r")
    assert hip.type == "hinge" and hip.dofs[0].rotation and hip.dofs[0].range == [-1, 1]
    assert len(model.meshes["femur_r"]) == 1 and "tibia_r" not in model.meshes
    np.testing.assert_allclose(model.world["femur_r"][:3, 3], [0.1, 0, 0.95])


def test_simm_reader(tmp_path):
    (tmp_path / "m.jnt").write_text(JNT)
    (tmp_path / "m.msl").write_text(MSL)
    (tmp_path / "pelvis.asc").write_text(ASC)
    model = simm.read(tmp_path)
    np.testing.assert_allclose(model.world["pelvis"][:3, 3], [0, 1, 0])
    femur = np.eye(4)
    femur[:3, :3] = Rotation.from_rotvec([0, 0, np.radians(30)]).as_matrix()
    femur[:3, 3] = [0.05, 1, 0]
    np.testing.assert_allclose(model.world["femur"], femur, atol=1e-12)
    (hip,) = [j for j in model.joints if j.name == "hip"]
    (dof,) = hip.dofs
    assert dof.coordinate == "hip_flexion" and dof.default == pytest.approx(np.radians(30))
    np.testing.assert_allclose(dof.range, np.radians([-90, 90]))
    (muscle,) = model.muscles
    assert [p.conditional for p in muscle.path] == [False, False, True]
    assert (muscle.max_force, muscle.optimal_fiber_length, muscle.tendon_slack_length) == (100, 0.05, 0.08)
    np.testing.assert_allclose(model.meshes["pelvis"][0][0][1], [0.01, 1, 0])
