import json

import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from musclegen import m4, shapes, volume
from musclegen.geometry import surface_points


def open_box() -> trimesh.Trimesh:
    box = trimesh.creation.box([0.02, 0.02, 0.04])
    return trimesh.Trimesh(box.vertices, box.faces[1:], process=False)


def test_winding_number_fills_an_open_mesh():
    mesh = open_box()
    assert not mesh.is_watertight
    assert shapes.inside(mesh, np.array([[0, 0, 0], [0.05, 0, 0]])).tolist() == [True, False]
    grid = volume.Grid.around(mesh.vertices, 0.004, 0.001)
    assert shapes.mask(mesh, grid).sum() * grid.voxel == pytest.approx(0.02 * 0.02 * 0.04, rel=0.15)


def test_dice():
    a = np.zeros(10, bool)
    b = np.zeros(10, bool)
    a[:4], b[2:6] = True, True
    assert shapes.dice(a, b) == 0.5 and shapes.dice(a, a) == 1 and shapes.dice(b[:0], b[:0]) == 0


def test_centreline_runs_from_start_to_end_through_the_body():
    t = np.linspace(0, 1, 2000)
    points = np.c_[0.1 * np.sin(np.pi * t), np.zeros_like(t), t]
    line = shapes.centreline(points, np.array([0, 0, 1.0]), np.array([0, 0, 0.0]), 5)
    assert len(line) == 5 and np.all(np.diff(line[:, 2]) < 0)
    np.testing.assert_allclose(line[2, 0], 0.1, atol=0.01)


def test_ends_use_bone_contacts_in_proximal_order():
    bones = {
        "pelvis": surface_points(trimesh.creation.box([0.1, 0.1, 0.1]), 3000, seed=1) + np.array([0, 0, 1]),
        "femur": surface_points(trimesh.creation.box([0.05, 0.05, 0.5]), 3000, seed=2) + np.array([0.2, 0, 0.5]),
    }
    trees = {k: cKDTree(v) for k, v in bones.items()}
    muscle = np.r_[bones["femur"][bones["femur"][:, 2] < 0.4][:200], bones["pelvis"][:200]]
    first, origin, last, insertion = shapes.ends(muscle, trees, 0.001)
    assert (first, last) == ("pelvis", "femur") and origin[2] > insertion[2]
    lone = bones["femur"][:300]
    first, _, last, _ = shapes.ends(lone, {"femur": trees["femur"]}, 0.001)
    assert first == last == "femur"


def test_model_names_map_to_bodyparts3d():
    assert shapes.model_match("glmax2_r_tendon") == "right gluteus maximus"
    assert shapes.model_match("Ps_L3_TP_r_tendon") == "right psoas major"
    assert shapes.model_match("addmagIsch_r_tendon") == "right adductor magnus"
    assert shapes.model_match("unknown") is None


def test_load_sorts_bones_and_muscles_without_a_kind_column(tmp_path):
    folder = tmp_path / "rat"
    folder.mkdir()
    for name in ("mesh02", "M.test", "Rat_vert1", "other"):
        trimesh.creation.box([1, 1, 1]).export(folder / f"{name}.obj")
    (folder / "index.json").write_text(
        json.dumps([{"name": n, "file": f"{n}.obj"} for n in ("mesh02", "M.test", "Rat_vert1", "other")])
    )
    ref = shapes.load(tmp_path, "rat")
    assert list(ref.bones) == ["pelvis", "femur"] and list(ref.muscles) == ["M.test"]
    np.testing.assert_allclose(np.ptp(ref.bones["femur"].vertices, 0), 0.001)


def test_keys_and_profile_floor():
    assert m4.key("lateral head of right gastrocnemius") == "lateral_head_of_gastrocnemius"
    assert m4.key("M.vastus l") == "vastus_l"
    np.testing.assert_allclose(volume.profile(5, 1.0), 1)
    assert volume.profile(5)[0] == pytest.approx(0.35)
