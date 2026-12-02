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
