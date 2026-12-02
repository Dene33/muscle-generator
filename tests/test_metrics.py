import json
import subprocess

import pytest

from musclegen import metrics


def test_rounded_and_flatten():
    assert metrics.rounded({"a": [1.23456789, 2], "b": 0.1 + 0.2}) == {"a": [1.23457, 2], "b": 0.3}
    assert metrics.flatten({"m1": {"a": 1, "b": {"c": 2}}}) == {"m1.a": 1, "m1.b.c": 2}


def test_record_writes_stage_files_and_run_log(tmp_path):
    metrics.record("m1", {"x": 1 / 3}, {"seconds": 1.0}, {"p": 1}, {}, folder=tmp_path)
    metrics.record("m1", {"x": 0.5}, {"seconds": 2.0}, {"p": 2}, {"p": 2}, folder=tmp_path)
    assert json.loads((tmp_path / "m1.json").read_text()) == {"x": 0.333333}
    runs = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert [r["overrides"] for r in runs] == [{}, {"p": 2}]
    assert runs[0]["params"] != runs[1]["params"]


def test_measured_reports_time_and_memory():
    with metrics.measured() as perf:
        sum(range(1000))
    assert perf["seconds"] >= 0 and perf["peak_rss_mb"] > 0


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.org")
    git("config", "user.name", "t")
    folder = tmp_path / "metrics"
    folder.mkdir()
    for value in (1, 2):
        (folder / "m1.json").write_text(json.dumps({"x": value, "y": {"z": 5}}))
        (folder / "m1.perf.json").write_text(json.dumps({"seconds": value}))
        git("add", ".")
        git("commit", "-q", "-m", f"v{value}")
    (folder / "m1.json").write_text(json.dumps({"x": 3, "y": {"z": 5}}))
    return tmp_path, folder


def test_diff_between_revisions_and_working_tree(repo):
    root, folder = repo
    head = metrics.at_revision("HEAD", folder, root)
    assert head == {"m1.x": 2, "m1.y.z": 5}
    assert metrics.diff(metrics.at_revision("HEAD~1", folder, root), metrics.at_revision(None, folder, root)) == [
        ("m1.x", 1, 3)
    ]


def test_history_of_one_metric(repo):
    root, folder = repo
    assert [value for _, _, value in metrics.history("m1.x", folder, root)] == [2, 1]
