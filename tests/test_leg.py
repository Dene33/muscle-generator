import numpy as np
import pytest

from musclegen.leg import Bone, Dof, Joint, Leg, Model, Muscle, PathPoint, mirror_x, right_leg


def muscle(name, *bones):
    return Muscle(name, [PathPoint(b, [0, 0, 0], [0.1 * i, 0, 0], False) for i, b in enumerate(bones)])


def model(**changes):
    parent = {
        "pelvis": "ground",
        "femur_r": "pelvis",
        "femur_l": "pelvis",
        "tibia_r": "femur_r",
        "tibia_l": "femur_l",
        "toes_r": "tibia_r",
        "tail": "pelvis",
    }
    bodies = sorted(["ground", *parent])
    muscles = [
        muscle("glmax_r", "pelvis", "femur_r"),
        muscle("glmax_l", "pelvis", "femur_l"),
        muscle("crossing", "femur_l", "tibia_r"),
        muscle("cfl", "tail", "femur_r"),
        muscle("ta_r", "tibia_r", "toes_r"),
        muscle("arm", "pelvis", "tail"),
    ]
    base = dict(
        bodies=bodies, parent=parent, joints=[], muscles=muscles, meshes={}, world={b: np.eye(4) for b in bodies}
    )
    return Model(**{**base, **changes})


def test_right_leg_keeps_right_chain_and_attachment_bones():
    femur, bones, keep = right_leg(model())
    assert femur == "femur_r"
    assert bones == ["femur_r", "pelvis", "tail", "tibia_r", "toes_r"]
    assert [m.name for m in keep] == ["glmax_r", "cfl", "ta_r"]


def test_right_leg_prefers_proximal_femur_and_hint():
    m = model()
    m.parent["femur_r_distal"] = "femur_r"
    m.bodies.append("femur_r_distal")
    assert right_leg(m)[0] == "femur_r"
    m.parent["hind_femur"] = "pelvis"
    m.bodies.append("hind_femur")
    assert right_leg(m, femur_hint="hind")[0] == "hind_femur"


def test_right_leg_needs_a_femur():
    with pytest.raises(ValueError, match="no right femur"):
        right_leg(model(bodies=["ground", "pelvis"], parent={"pelvis": "ground"}))


def test_mirror_flips_x_and_keeps_meshes_outward():
    tetra = (
        np.array([[1.0, 0, 0], [2, 0, 0], [1, 1, 0], [1, 0, 1]]),
        np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]),
    )
    frame = np.eye(4)
    frame[:3, 3] = [0.5, 0.2, 0.1]
    joint = Joint("hip_l", "pelvis", "femur_l", "hinge", [0.3, 0, 0], [Dof("hip_l", True, [0, 0, 1], [1.0, 0, 0])])
    source = Model(
        ["femur_l", "femur_r", "pelvis"],
        {"femur_l": "pelvis", "femur_r": "pelvis"},
        [joint],
        [muscle("t_left_SM", "pelvis", "femur_l")],
        {"femur_l": [tetra]},
        {"femur_l": frame, "femur_r": frame, "pelvis": np.eye(4)},
    )
    out = mirror_x(source, {"femur_l": "femur_r"}, {"femur_r"}, "t_left_")
    assert out.bodies == ["femur_r", "pelvis"] and out.parent == {"femur_r": "pelvis"}
    assert out.muscles[0].name == "SM_r" and out.muscles[0].path[1].bone == "femur_r"
    assert out.muscles[0].path[1].world == [-0.1, 0, 0]
    assert out.joints[0].origin == [-0.3, 0, 0] and out.joints[0].dofs[0].axis_world == [1.0, 0, 0]
    np.testing.assert_allclose(out.world["femur_r"][:3, 3], [-0.5, 0.2, 0.1])
    assert np.linalg.det(out.world["femur_r"][:3, :3]) == pytest.approx(1)
    import trimesh

    before = trimesh.Trimesh(*tetra, process=False).volume
    after = trimesh.Trimesh(*out.meshes["femur_r"][0], process=False).volume
    assert before > 0 and after == pytest.approx(before)


def test_leg_json_round_trip(tmp_path):
    leg = Leg(
        "x",
        "Species",
        "birds",
        True,
        False,
        False,
        "CC0",
        "url",
        "file",
        "",
        "m",
        "right",
        "model default",
        [Bone("femur", "femur", "pelvis", "bones/femur.ply", np.eye(4).tolist())],
        [
            Joint(
                "hip",
                "pelvis",
                "femur",
                "CustomJoint",
                [0, 0, 0],
                [Dof("q", True, [0, 0, 1], [0, 0, 1], [-1, 1], 0.0, False)],
            )
        ],
        [muscle("a", "pelvis", "femur")],
    )
    path = tmp_path / "leg.json"
    path.write_text(leg.to_json())
    assert Leg.load(path) == leg
