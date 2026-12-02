import datetime
import hashlib
import json
import resource
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "metrics"


def rounded(value, digits: int = 6):
    if isinstance(value, float):
        return float(f"{value:.{digits}g}")
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [rounded(v, digits) for v in value]
    return value


def flatten(value, prefix: str = "") -> dict:
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in flatten(item, f"{prefix}{key}.").items()}
    return {prefix.rstrip("."): value}


def git(*args: str, root: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False).stdout.strip()


def params_hash(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]


@contextmanager
def measured():
    perf: dict = {}
    start = time.perf_counter()
    try:
        yield perf
    finally:
        perf["seconds"] = round(time.perf_counter() - start, 1)
        children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        perf["peak_rss_mb"] = round(max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, children) / 1024)


def record(stage: str, metrics: dict, perf: dict, params: dict, overrides: dict, folder: Path = METRICS) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if not overrides:
        (folder / f"{stage}.json").write_text(json.dumps(rounded(metrics), indent=1, sort_keys=True) + "\n")
        (folder / f"{stage}.perf.json").write_text(json.dumps(perf, indent=1, sort_keys=True) + "\n")
    run = dict(
        time=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        stage=stage,
        commit=git("rev-parse", "--short", "HEAD"),
        dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
        params=params_hash(params),
        overrides=overrides,
        metrics=rounded(metrics),
        perf=perf,
    )
    with open(folder / "runs.jsonl", "a") as log:
        log.write(json.dumps(run, sort_keys=True) + "\n")


def at_revision(revision: str | None, folder: Path = METRICS, root: Path = ROOT) -> dict:
    out = {}
    if revision is None:
        files = {p.name: p.read_text() for p in sorted(folder.glob("*.json")) if not p.name.endswith(".perf.json")}
    else:
        names = git("ls-tree", "--name-only", revision, f"{folder.relative_to(root)}/", root=root).splitlines()
        files = {
            Path(n).name: git("show", f"{revision}:{n}", root=root)
            for n in names
            if n.endswith(".json") and not n.endswith(".perf.json")
        }
    for name, text in files.items():
        out.update(flatten(json.loads(text), f"{name.removesuffix('.json')}."))
    return out


def diff(before: dict, after: dict) -> list[tuple[str, object, object]]:
    return [(k, before.get(k), after.get(k)) for k in sorted(set(before) | set(after)) if before.get(k) != after.get(k)]


def history(key: str, folder: Path = METRICS, root: Path = ROOT) -> list[tuple[str, str, object]]:
    stage = key.split(".")[0]
    path = f"{folder.relative_to(root)}/{stage}.json"
    rows = []
    for line in git("log", "--format=%h %ad", "--date=short", "--", path, root=root).splitlines():
        commit, date = line.split()
        rows.append(
            (commit, date, flatten(json.loads(git("show", f"{commit}:{path}", root=root)), f"{stage}.").get(key))
        )
    return rows
