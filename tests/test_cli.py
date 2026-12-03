import pytest

from musclegen import cli, m1


def test_params_files_cover_every_stage_field():
    params, changed = cli.load_params("m1", [])
    assert changed == {}
    assert m1.Params(**params) == m1.Params()
    assert set(cli.load_params("stroke", [])[0]) == {"seed", "samples", "stresses", "bodies"}


def test_overrides_are_typed_and_checked():
    params, changed = cli.load_params("m1", ["growth_rounds=1000", "donors=[bonobo]"])
    assert changed == {"growth_rounds": 1000, "donors": ["bonobo"]}
    assert params["growth_rounds"] == 1000
    with pytest.raises(SystemExit, match="unknown parameter"):
        cli.load_params("m1", ["nope=1"])


def test_parser_knows_the_stages():
    for argv in (
        ["build"],
        ["m1", "--set", "a=1"],
        ["stroke"],
        ["data", "verify"],
        ["metrics", "diff", "HEAD~1"],
        ["render"],
        ["volumes"],
    ):
        assert cli.parser().parse_args(argv).run


def test_contact_sheet_places_views_side_by_side(tmp_path):
    from PIL import Image

    from musclegen.gallery import contact_sheet

    paths = []
    for i, colour in enumerate(("red", "blue")):
        paths.append(tmp_path / f"{i}.png")
        Image.new("RGB", (4, 3), colour).save(paths[-1])
    sheet = Image.open(contact_sheet(paths, tmp_path / "sheet.png"))
    assert sheet.size == (8, 3) and sheet.getpixel((5, 1)) == (0, 0, 255)


def test_blender_comes_from_the_environment_or_path(monkeypatch):
    monkeypatch.setenv("BLENDER", "/opt/blender/blender")
    assert cli.blender_path() == "/opt/blender/blender"
    monkeypatch.delenv("BLENDER")
    monkeypatch.setattr(cli.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert cli.blender_path() == "/usr/bin/blender"
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="Blender not found"):
        cli.blender_path()
