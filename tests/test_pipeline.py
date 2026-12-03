import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from musclegen import borrow, dataset, m1, m3, m4, m4b, stroke

ROOT = Path(__file__).resolve().parents[1]
DATA, GOLDEN = ROOT / "data", ROOT / "tests" / "golden"
RAJAGOPAL = DATA / "raw" / "rajagopal" / "Rajagopal2016.osim"
needs_volumes = pytest.mark.skipif(
    not (DATA / "volumes" / "human" / "index.json").exists(), reason="needs the prepared volumes"
)
needs_data = pytest.mark.skipif(
    not (DATA / "legs" / "index.json").exists(), reason="needs the downloaded data and a built dataset"
)
COARSE = dict(voxels_per_leg=120, fit_samples=1500, snap_samples=20000)


def digests(folder: Path) -> dict[str, str]:
    files = [p for p in sorted(folder.rglob("*")) if p.suffix in {".json", ".ply"}]
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def golden(name: str):
    return json.loads((GOLDEN / name).read_text())


@pytest.mark.slow
@needs_data
def test_build_matches_golden_for_any_worker_count(tmp_path):
    serial = dataset.build(DATA, tmp_path / "serial", workers=1)
    parallel = dataset.build(DATA, tmp_path / "parallel", workers=4)
    assert serial == parallel == golden("build.json")
    assert digests(tmp_path / "serial") == digests(tmp_path / "parallel") == golden("legs.sha256.json")


@pytest.mark.slow
@needs_data
def test_m1_reproduces_golden_report_and_passes_gates(tmp_path):
    report = m1.run(m1.Params(), DATA / "legs", RAJAGOPAL, tmp_path, log=lambda *a: None)
    assert (
        hashlib.sha256((tmp_path / "report.json").read_bytes()).hexdigest() == golden("m1.sha256.json")["report.json"]
    )
    summary = m1.summary(report)
    assert summary["overlap_pairs"] == 0
    assert summary["same_bones"] == summary["muscles"] == 36
    assert summary["attachment_error_median"] <= 0.045
    assert 0.95 <= summary["volume_ratio_median"] <= 1.05
    assert summary["bone_depth_max_mm"] <= 1.5


@pytest.mark.slow
@needs_data
def test_m1_does_not_depend_on_hash_seed(tmp_path):
    code = (
        "import sys; from pathlib import Path; from musclegen import m1; "
        f"m1.run(m1.Params(**{COARSE!r}), Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), log=lambda *a: None)"
    )
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        subprocess.run(
            [sys.executable, "-W", "ignore", "-c", code, str(DATA / "legs"), str(RAJAGOPAL), str(tmp_path / seed)],
            env=env,
            check=True,
        )
    assert (tmp_path / "1" / "report.json").read_bytes() == (tmp_path / "2" / "report.json").read_bytes()
    assert (tmp_path / "1" / "gibbon.glb").read_bytes() == (tmp_path / "2" / "gibbon.glb").read_bytes()


@pytest.mark.slow
@needs_data
def test_stroke_matches_golden():
    params = yaml.safe_load((ROOT / "params" / "stroke.yaml").read_text())
    result = stroke.run(
        [stroke.Body(**b) for b in params["bodies"]],
        DATA / "raw" / "git",
        params["stresses"],
        params["seed"],
        params["samples"],
    )
    canonical = json.dumps(json.loads(json.dumps(result)), sort_keys=True).encode()
    assert hashlib.sha256(canonical).hexdigest() == golden("stroke.sha256.json")["stroke.json"]


@pytest.mark.integration
@needs_data
def test_m1_coarse_end_to_end(tmp_path):
    summary = m1.summary(m1.run(m1.Params(**COARSE), DATA / "legs", RAJAGOPAL, tmp_path, log=lambda *a: None))
    assert summary["overlap_cm3"] < 1e-5 * summary["volume_total_cm3"]
    assert summary["same_bones"] == summary["muscles"] == 36
    assert summary["attachment_error_median"] < 0.06
    assert (tmp_path / "gibbon.glb").stat().st_size > 1e6


@pytest.mark.integration
@needs_data
def test_m3_borrows_within_apes_and_does_not_depend_on_workers():
    ids = ["gibbon", "siamang", "macaque", "dog", "alligator"]
    reports = []
    for workers in (1, 3):
        params = borrow.Params(folds={"apes": ["gibbon"]}, samples=1500, workers=workers)
        skeletons = borrow.skeletons(DATA / "legs", params, ids)
        reports.append(m3.build_report(borrow.pairs(skeletons, params), skeletons, params))
    assert json.dumps(reports[0], sort_keys=True) == json.dumps(reports[1], sort_keys=True)
    pairs = {p["donor"]: p for p in reports[0]["pairs"]}
    assert pairs["siamang"]["bend"]["median"] < 0.07 and pairs["siamang"]["bend"]["same_region"] == 1
    assert pairs["siamang"]["joint_error"] < 0.05
    assert pairs["alligator"]["bend"]["median"] > pairs["siamang"]["bend"]["median"]
    gibbon = reports[0]["choices"]["gibbon"]["hidden"]
    assert gibbon["bend"]["donor"] in {"siamang", "macaque"} and gibbon["vote"]["donor"] == "2 primates"
    assert m3.summary({**reports[0], "pairs": reports[0]["pairs"]})["targets"] == 1


@pytest.mark.integration
@pytest.mark.skipif(not (DATA / "volumes" / "human" / "index.json").exists(), reason="needs the prepared volumes")
def test_m4_grows_human_shapes_without_overlap(tmp_path):
    params = m4.Params(cases=["human:centre"], voxels_per_leg=120, snap_samples=20000)
    summary = m4.summary(m4.run(params, DATA / "volumes", DATA / "legs", tmp_path, log=lambda *a: None))["human_centre"]
    assert summary["muscles"] == 41 and summary["overlap_pairs"] == 0
    assert summary["dice_median"] > 0.5
    assert (tmp_path / "human_centre.glb").stat().st_size > 0 and (tmp_path / "human_centre_slices.png").exists()
    with np.load(tmp_path / "human_centre.npz") as case:
        assert len(case["units"]) == 41 and case["owner"].shape == tuple(case["bone_label"].shape)
        assert set(np.unique(case["owner"])) == set(range(-1, 41))


def run_m4b(m4_out: Path, out: Path, **changes) -> dict:
    params = m4b.Params(**changes)
    report = m4b.run(
        params, m4.Params(), DATA / "volumes", DATA / "legs", DATA / "raw", m4_out, out, log=lambda *a: None
    )
    return m4b.summary(dict(cases=report), params)


@pytest.mark.integration
@needs_volumes
def test_m4b_fibres_stay_in_their_muscles_and_turn_the_right_way(tmp_path):
    coarse = m4.Params(cases=["human:centre", "human:model"], voxels_per_leg=120, snap_samples=20000)
    m4.run(coarse, DATA / "volumes", DATA / "legs", tmp_path / "m4", log=lambda *a: None)
    summary = run_m4b(
        tmp_path / "m4", tmp_path / "m4b", cases=["human:centre", "human:model"], fibres=16, points=12, min_fibres=8
    )
    for case in ("human_centre", "human_model"):
        s = summary[case]
        assert s["inside_own_min"] == 1.0 and s["inside_other_max"] == 0.0
        assert s["completion"] >= 0.95 and s["right_bones"] == 1.0
        assert s["arms.sign_agreement"] >= 0.85
    assert (tmp_path / "m4b" / "human_model.glb").stat().st_size > 0


@pytest.mark.slow
@needs_volumes
def test_m4b_reproduces_golden_report_and_passes_gates(tmp_path):
    m4.run(m4.Params(), DATA / "volumes", DATA / "legs", tmp_path / "m4", log=lambda *a: None)
    summary = run_m4b(tmp_path / "m4", tmp_path / "m4b")
    digest = hashlib.sha256((tmp_path / "m4b" / "report.json").read_bytes()).hexdigest()
    assert digest == golden("m4b.sha256.json")["report.json"]
    for case in ("human_centre", "human_model", "rat_centre"):
        assert summary[case]["inside_own_min"] == 1.0 and summary[case]["inside_other_max"] == 0.0
        assert summary[case]["completion"] >= 0.95 and summary[case]["right_bones"] == 1.0
    for case in ("human_real", "human_centre", "human_model"):
        assert summary[case]["arms.sign_agreement"] >= 0.9


@pytest.mark.slow
@needs_volumes
def test_m4b_does_not_depend_on_workers_or_hash_seed(tmp_path):
    m4_out = tmp_path / "m4"
    m4.run(m4.Params(cases=["human:model"]), DATA / "volumes", DATA / "legs", m4_out, log=lambda *a: None)
    code = (
        "import sys; from pathlib import Path; from musclegen import m4, m4b; d = Path(sys.argv[1]); "
        "m4b.run(m4b.Params(cases=['human:model'], workers=int(sys.argv[3])), m4.Params(), d / 'volumes', d / 'legs', "
        "d / 'raw', Path(sys.argv[2]), Path(sys.argv[4]), log=lambda *a: None)"
    )
    for seed, workers in (("1", "1"), ("2", "3")):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        subprocess.run(
            [sys.executable, "-W", "ignore", "-c", code, str(DATA), str(m4_out), workers, str(tmp_path / seed)],
            env=env,
            check=True,
        )
    for name in ("report.json", "human_model.glb"):
        assert (tmp_path / "1" / name).read_bytes() == (tmp_path / "2" / name).read_bytes()
