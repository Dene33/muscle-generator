import json

import numpy as np
import pytest
import trimesh
from models import write_v4

from musclegen import dataset
from musclegen.leg import Bone, Leg, Muscle, PathPoint
from musclegen.sources import Source


@pytest.fixture
def data(tmp_path):
    write_v4(tmp_path / "extracted" / "fake")
    return tmp_path


def fake(id_="fake", family="mammal"):
    return Source(
        id_, "opensim", "extracted/fake/model.osim", "Fakus", "birds", True, family, "CC0", "https://example.org"
    )


def test_build_leg_writes_schema_meshes_and_checks(data):
    entry, summary = dataset.build_leg(fake(), data, data / "legs")
    leg = Leg.load(data / "legs" / "fake" / "leg.json")
    assert [b.name for b in leg.bones] == ["femur_r", "pelvis", "tibia_r"]
    assert (data / "legs" / "fake" / "bones" / "femur_r.ply").exists()
    assert leg.file == "extracted/fake/model.osim" and leg.side == "right"
    assert [j.name for j in leg.joints] == ["ground_pelvis", "hip_r", "knee_r"]
    assert leg.muscles[0].record is None and leg.muscles[0].record_note == "not recognised"
    assert summary["notes"] == ["femur_r is a placeholder", "pelvis has no mesh", "tibia_r has no mesh"]
    assert (entry["muscles"], entry["ends_no_surface"], entry["ends_ok"]) == (1, 2, 0)


def test_attachment_offsets_scale_by_bone_size():
    box = trimesh.creation.box((1, 2, 4)).subdivide().subdivide()
    near, far = [0.5, 1, 2], [0.9, 1, 2]
    leg = Leg(
        "x",
        "",
        "",
        True,
        False,
        False,
        "",
        "",
        "",
        "",
        "m",
        "right",
        "",
        [Bone("b", "femur", None, "bones/b.ply", None)],
        [],
        [Muscle("m", [PathPoint("b", near, near, False), PathPoint("b", far, far, False)])],
    )
    assert dataset.attachment_offsets(leg, {"b": box}) == []
    assert leg.muscles[0].origin_off == pytest.approx(0, abs=1e-12)
    assert leg.muscles[0].insertion_off == pytest.approx(0.1, rel=1e-6)


def test_merged_offsets_faces():
    a = (np.zeros((3, 3)), np.array([[0, 1, 2]]))
    mesh = dataset.merged([a, a])
    assert mesh.faces.tolist() == [[0, 1, 2], [3, 4, 5]]


def test_build_writes_index_summary_coverage(data):
    metrics = dataset.build(data, data / "legs", workers=2, sources=[fake("a", "frog"), fake("b", "functional")])
    index = json.loads((data / "legs" / "index.json").read_text())
    assert [e["id"] for e in index] == ["a", "b"] and index[1]["functional_groups"]
    coverage = json.loads((data / "legs" / "coverage.json").read_text())
    assert coverage["legs_per_group"] == {"birds": 1}
    assert metrics == dict(
        legs=2, muscles=2, mapped=1, ends_ok=0, ends_off=0, ends_no_surface=4, groups_used=1, groups_in_all_anatomical=1
    )


def test_mesh_file_names_are_safe():
    assert dataset.mesh_file("r femur(1)/x") == "r_femur_1__x.ply"


def test_gallery_draws_every_leg(data):
    from musclegen.gallery import gallery

    write_v4(data / "extracted" / "fake")
    (data / "extracted" / "fake" / "Geometry" / "femur.obj").write_text(
        trimesh.exchange.obj.export_obj(trimesh.creation.box((0.02, 0.3, 0.02)).subdivide().subdivide())
    )
    dataset.build(data, data / "legs", workers=1, sources=[fake("a"), fake("b")])
    out = gallery(data / "legs", data / "legs" / "gallery.png", columns=2)
    assert out.stat().st_size > 1000
