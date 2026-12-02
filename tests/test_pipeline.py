import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from musclegen import dataset, m1, stroke

ROOT = Path(__file__).resolve().parents[1]
DATA, GOLDEN = ROOT / "data", ROOT / "tests" / "golden"
RAJAGOPAL = DATA / "raw" / "rajagopal" / "Rajagopal2016.osim"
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
    assert json.loads(json.dumps(result)) == golden("stroke.json")


@pytest.mark.integration
@needs_data
def test_m1_coarse_end_to_end(tmp_path):
    summary = m1.summary(m1.run(m1.Params(**COARSE), DATA / "legs", RAJAGOPAL, tmp_path, log=lambda *a: None))
    assert summary["overlap_cm3"] < 1e-5 * summary["volume_total_cm3"]
    assert summary["same_bones"] == summary["muscles"] == 36
    assert summary["attachment_error_median"] < 0.06
    assert (tmp_path / "gibbon.glb").stat().st_size > 1e6
