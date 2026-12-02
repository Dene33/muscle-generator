import json

from musclegen.sources import BY_ID, SOURCES, git_head, manifest, verify


def test_sources_are_unique_and_typed():
    assert len(BY_ID) == len(SOURCES) == 37
    assert {s.reader for s in SOURCES} == {"opensim", "mujoco", "simm"}
    assert BY_ID["coelophysis"].reconstruction and not BY_ID["chicken"].reconstruction
    assert BY_ID["frog"].mirror and BY_ID["tinamou"].drop_left_prefixed


def test_git_head_reads_loose_and_packed_refs(tmp_path):
    repo = tmp_path / "r"
    (repo / ".git" / "refs" / "heads").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (repo / ".git" / "packed-refs").write_text("# pack\nabc123 refs/heads/main\n")
    assert git_head(repo) == "abc123"
    (repo / ".git" / "refs" / "heads" / "main").write_text("def456\n")
    assert git_head(repo) == "def456"
    (repo / ".git" / "HEAD").write_text("0123abcd\n")
    assert git_head(repo) == "0123abcd"
    assert git_head(tmp_path) is None


def test_manifest_and_verify(tmp_path):
    raw = tmp_path / "raw"
    (raw / "git" / "repo" / ".git").mkdir(parents=True)
    (raw / "git" / "repo" / ".git" / "HEAD").write_text("feed\n")
    (raw / "cat").mkdir()
    (raw / "cat" / "a.zip").write_bytes(b"zip")
    recorded = tmp_path / "manifest.json"
    recorded.write_text(json.dumps(manifest(raw)))
    assert manifest(raw)["git"] == {"repo": "feed"}
    assert verify(raw, recorded) == []
    (raw / "cat" / "a.zip").write_bytes(b"changed")
    (raw / "cat" / "b.zip").write_bytes(b"new")
    assert verify(raw, recorded) == ["files: cat/a.zip", "files: cat/b.zip"]
