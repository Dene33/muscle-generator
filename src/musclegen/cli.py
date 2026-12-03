import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from . import borrow, dataset, m1, m3, m4, m4b, metrics, prepare, sources, stroke
from .gallery import contact_sheet, gallery
from .readers.opensim import inventory

ROOT = metrics.ROOT
DATA = ROOT / "data"
RAW, EXTRACTED, LEGS, VOLUMES = DATA / "raw", DATA / "extracted", DATA / "legs", DATA / "volumes"
MANIFEST = DATA / "raw.manifest.json"
PARAMS = ROOT / "params"
RESULTS = ROOT / "results"
LUCY_FBX = (
    EXTRACTED
    / "australopithecus/rsos230356_si_003/S13_ModellingScene/Data/Data/MuscleReconstruction_AlternativeFileFormat.fbx"
)


def load_params(stage: str, overrides: list[str]) -> tuple[dict, dict]:
    params = yaml.safe_load((PARAMS / f"{stage}.yaml").read_text()) or {}
    changed = {}
    for item in overrides:
        key, _, value = item.partition("=")
        if key not in params:
            raise SystemExit(f"unknown parameter {key!r} for {stage}; known: {', '.join(sorted(params))}")
        changed[key] = params[key] = yaml.safe_load(value)
    return params, changed


def logger():
    t0 = time.perf_counter()
    return lambda *a: print(f"[{time.perf_counter() - t0:6.1f}s]", *a, flush=True)


def cmd_data(args) -> None:
    if args.action == "manifest":
        MANIFEST.write_text(json.dumps(sources.manifest(RAW), indent=1, sort_keys=True) + "\n")
        print("wrote", MANIFEST)
    elif args.action == "verify":
        problems = sources.verify(RAW, MANIFEST)
        print("\n".join(problems) or "raw data matches the manifest")
        if problems:
            raise SystemExit(1)
    elif args.action == "extract":
        prepare.extract_all(RAW, EXTRACTED)
        print("patched", prepare.patch_frog(RAW, EXTRACTED))
    elif args.action == "inventory":
        for source in sources.SOURCES:
            if source.reader == "opensim":
                print(source.id, json.dumps(inventory(DATA / source.path)))


def cmd_build(args) -> None:
    params, changed = load_params("build", args.set)
    with metrics.measured() as perf:
        result = dataset.build(DATA, LEGS, workers=params["workers"])
        gallery(LEGS, LEGS / "gallery.png")
    metrics.record("build", result, perf, params, changed)
    print(json.dumps(result), perf)


def cmd_volumes(args) -> None:
    human = prepare.human_volumes(RAW, EXTRACTED, VOLUMES / "human")
    rat = prepare.rat_volumes(RAW, VOLUMES / "rat")
    blender("fbx_to_obj.py", LUCY_FBX, VOLUMES / "australopithecus")
    print(len(human), "human parts,", len(rat), "rat objects, Lucy converted")


def cmd_m1(args) -> None:
    params, changed = load_params("m1", args.set)
    out = RESULTS / "m1" if not changed else RESULTS / "experiments" / f"m1-{metrics.params_hash(params)}"
    with metrics.measured() as perf:
        report = m1.run(m1.Params(**params), LEGS, RAW / "rajagopal" / "Rajagopal2016.osim", out, log=logger())
    metrics.record("m1", m1.summary(report), perf, params, changed)
    print("wrote", out)


def cmd_m3(args) -> None:
    params, changed = load_params("m3", args.set)
    out = RESULTS / "m3" if not changed else RESULTS / "experiments" / f"m3-{metrics.params_hash(params)}"
    log = logger()
    with metrics.measured() as perf:
        report = m3.run(borrow.Params(**params), LEGS, out, log=log)
    metrics.record("m3", m3.summary(report), perf, params, changed)
    log("wrote", out)


def cmd_m4(args) -> None:
    params, changed = load_params("m4", args.set)
    out = RESULTS / "m4" if not changed else RESULTS / "experiments" / f"m4-{metrics.params_hash(params)}"
    log = logger()
    with metrics.measured() as perf:
        report = m4.run(m4.Params(**params), VOLUMES, LEGS, out, log=log)
    metrics.record("m4", m4.summary(report), perf, params, changed)
    log("wrote", out)


def cmd_m4b(args) -> None:
    params, changed = load_params("m4b", args.set)
    out = RESULTS / "m4b" if not changed else RESULTS / "experiments" / f"m4b-{metrics.params_hash(params)}"
    m4_params = m4.Params(**load_params("m4", [])[0])
    log = logger()
    with metrics.measured() as perf:
        report = m4b.run(m4b.Params(**params), m4_params, VOLUMES, LEGS, RAW, RESULTS / "m4", out, log=log)
    metrics.record("m4b", m4b.summary(dict(cases=report), m4b.Params(**params)), perf, params, changed)
    log("wrote", out)


def cmd_stroke(args) -> None:
    params, changed = load_params("stroke", args.set)
    bodies = [stroke.Body(**b) for b in params["bodies"]]
    with metrics.measured() as perf:
        result = stroke.run(bodies, RAW / "git", params["stresses"], params["seed"], params["samples"])
    (RESULTS / "stroke.json").write_text(json.dumps(result, indent=1) + "\n")
    metrics.record("stroke", stroke.summary(result), perf, params, changed)


def blender_path() -> str:
    found = os.environ.get("BLENDER") or shutil.which("blender")
    if not found:
        raise SystemExit("Blender not found: put it on PATH or set BLENDER")
    return found


def blender(script: str, *args: Path) -> None:
    subprocess.run(
        [
            blender_path(),
            "-b",
            "--factory-startup",
            "-P",
            str(ROOT / "scripts" / "blender" / script),
            "--",
            *map(str, args),
        ],
        check=True,
        capture_output=True,
    )


def cmd_render(args) -> None:
    folder = RESULTS / "m1"
    for show in ("volumes", "lines"):
        blender("render.py", folder / "gibbon.glb", folder / "camera.json", folder / "gibbon", Path(show))
        contact_sheet([folder / f"gibbon_{show}_{v}.png" for v in "abcd"], folder / f"gibbon_{show}_sheet.png")
    print("rendered", folder)


def cmd_metrics(args) -> None:
    if args.action == "diff":
        before = metrics.at_revision(args.before or "HEAD")
        after = metrics.at_revision(args.after)
        for key, a, b in metrics.diff(before, after):
            print(f"{key:60s} {a!s:>14} -> {b!s:<14}")
    elif args.action == "log":
        for commit, date, value in metrics.history(args.key):
            print(commit, date, value)
    elif args.action == "runs":
        for line in (metrics.METRICS / "runs.jsonl").read_text().splitlines()[-args.last :]:
            run = json.loads(line)
            print(
                run["time"],
                run["stage"],
                run["commit"],
                "dirty" if run["dirty"] else "clean",
                run["params"],
                run["overrides"],
                run["perf"],
            )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="musclegen")
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("data")
    d.add_argument("action", choices=["manifest", "verify", "extract", "inventory"])
    d.set_defaults(run=cmd_data)
    for name, run in (
        ("build", cmd_build),
        ("m1", cmd_m1),
        ("m3", cmd_m3),
        ("m4", cmd_m4),
        ("m4b", cmd_m4b),
        ("stroke", cmd_stroke),
    ):
        s = sub.add_parser(name)
        s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        s.set_defaults(run=run)
    sub.add_parser("volumes").set_defaults(run=cmd_volumes)
    sub.add_parser("render").set_defaults(run=cmd_render)
    m = sub.add_parser("metrics")
    m.add_argument("action", choices=["diff", "log", "runs"])
    m.add_argument("before", nargs="?")
    m.add_argument("after", nargs="?")
    m.add_argument("--key")
    m.add_argument("--last", type=int, default=10)
    m.set_defaults(run=cmd_metrics)
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.command == "metrics" and args.action == "log":
        args.key = args.key or args.before
    args.run(args)


if __name__ == "__main__":
    main(sys.argv[1:])
