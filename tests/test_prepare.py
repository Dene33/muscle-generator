import io
import json
import tarfile
import zipfile

import numpy as np
import pytest

from musclegen import archive, prepare


def make_zip(path, entries):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)


def test_extract_refuses_escaping_paths_and_junk(tmp_path):
    make_zip(tmp_path / "a.zip", {"ok/file.txt": "x", "../evil.txt": "y", "__MACOSX/._file": "z", "ok/.DS_Store": "q"})
    stats = archive.extract(tmp_path / "a.zip", tmp_path / "out")
    assert (tmp_path / "out" / "ok" / "file.txt").read_text() == "x"
    assert not (tmp_path / "evil.txt").exists()
    assert (stats.files, stats.skipped) == (1, 1)


def test_extract_refuses_links(tmp_path):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        link = tarfile.TarInfo("link")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tar.addfile(link)
    (tmp_path / "a.tar").write_bytes(buffer.getvalue())
    stats = archive.extract(tmp_path / "a.tar", tmp_path / "out")
    assert stats.skipped == 1 and not (tmp_path / "out" / "link").exists()


def test_extract_decodes_legacy_zip_names_as_cp437(tmp_path):
    make_zip(tmp_path / "a.zip", {"Y=#0.1.txt": "x"})
    (tmp_path / "b.zip").write_bytes((tmp_path / "a.zip").read_bytes().replace(b"Y=#0.1", b"Y=\xf10.1"))
    archive.extract(tmp_path / "b.zip", tmp_path / "out")
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["Y=±0.1.txt"]


def test_extract_all_unpacks_nested_archives_once(tmp_path):
    raw = tmp_path / "raw"
    (raw / "src").mkdir(parents=True)
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("deep.txt", "d")
    make_zip(raw / "src" / "Pack.zip", {"Data.zip": inner.getvalue(), "top.txt": "t"})
    (raw / "git").mkdir()
    make_zip(raw / "git" / "ignored.zip", {"x": "x"})
    prepare.extract_all(raw, tmp_path / "out", log=lambda *a: None)
    assert (tmp_path / "out" / "src" / "Pack" / "Data" / "deep.txt").read_text() == "d"
    assert not (tmp_path / "out" / "git").exists()
    prepare.extract_all(raw, tmp_path / "out", log=pytest.fail)


def test_patch_frog_removes_legacy_option(tmp_path):
    source = tmp_path / "raw" / prepare.FROG
    (source / "assets").mkdir(parents=True)
    (source / "assets" / "m.stl").write_text("solid")
    (source / "Kassina.xml").write_text('<mujoco><option timestep="0.001" collision="all"/></mujoco>')
    (source / "KassinaMuscleDefaults.xml").write_text("<mujoco/>")
    model = prepare.patch_frog(tmp_path / "raw", tmp_path / "out")
    assert model.read_text() == '<mujoco><option timestep="0.001"/></mujoco>'
    assert (tmp_path / "out" / "frog_model" / "assets" / "m.stl").exists()


def test_objects_to_obj_names_duplicates(tmp_path):
    tri = (np.eye(3), np.array([[0, 1, 2]]))
    table = prepare.objects_to_obj([("M.a", *tri), ("M.a", *tri)], tmp_path)
    assert [t["file"] for t in table] == ["M_a.obj", "M_a_1.obj"]
    assert json.loads((tmp_path / "index.json").read_text()) == table
