# Muscle generator

Give it a skeleton; it returns muscles as shaped volumes and lines with thickness, attached to the bones. The goals, decisions and milestones are in [plan.md](plan.md), and the data sources and known data faults are in [resources.md](resources.md).

## Run

```
uv sync                      # one locked environment (Python 3.12)
make all                     # data → legs → volumes → m1 → m3 → m4 → stroke; only stale stages rerun
make render                  # Blender (Cycles, CPU) pictures of results/m1
make test                    # unit + integration tests
make test-slow               # golden outputs, determinism, M1 gates (minutes)
```

Stages and outputs:

| Stage | Command | Output | Metrics |
|---|---|---|---|
| verify, extract | `musclegen data verify`, `data extract` | `data/extracted/` | the inputs are checked against `data/raw.manifest.json` |
| volumes | `musclegen volumes` | `data/volumes/` | |
| build | `musclegen build` | `data/legs/` (one `leg.json` per species) | `metrics/build.json` |
| m1 | `musclegen m1` | `results/m1/` (`.glb`, `report.json`) | `metrics/m1.json` |
| m3 | `musclegen m3` | `results/m3/` (`report.json`, `donors.png`) | `metrics/m3.json` |
| m4 | `musclegen m4` | `results/m4/` (`report.json`, slices, `.glb` per case) | `metrics/m4.json` |
| stroke | `musclegen stroke` | `results/stroke.json` | `metrics/stroke.json` |

Parameters live in `params/<stage>.yaml`.

## Experiments and progress

- To try a parameter change, run `python -m musclegen m1 --set growth_rounds=1000`. It writes `results/experiments/m1-<hash>/` and leaves the main results untouched.
- Every run, experiments included, adds one line to `metrics/runs.jsonl`. The line holds the commit, whether the tree had uncommitted changes, the parameter hash, the overrides, the metrics and the time taken.
- `python -m musclegen metrics diff HEAD~3` compares the metrics of a past commit with the working tree.
- `python -m musclegen metrics log m1.attachment_error_median` shows how one metric changed over the commits.
- `metrics/*.json` is committed with the code that produced it.

## Layout

```
src/musclegen/
  xmltools, meshio, geometry, sides   shared helpers
  leg                                 the leg.json schema (dataclasses), right-leg choice, mirroring
  readers/opensim, mujoco, simm       model readers → one Model type
  names, sources                      homology groups; the 37 sources with licences
  archive, prepare                    safe extraction, frog patch, volume conversion
  dataset, gallery                    the leg dataset and its picture
  transfer, volume, meshing, export   milestone 1: borrow, route, grow, mesh, write
  sculpt                              route, grow and mesh muscles on any skeleton
  borrow                              milestone 3: fit bones region by region, carry, score
  shapes                              milestone 4: real muscle shapes, their lines, Dice
  m1, m3, m4, stroke, metrics, cli    stages and tracking
scripts/blender/                      run inside Blender
tests/                                unit, integration, slow (golden + determinism)
```

## Data rules

- Everything under `data/raw` and `data/extracted` was downloaded, so treat it as untrusted.
- Run Python with `-I`, as the Makefile does. XML is parsed with `defusedxml`, and archives are extracted with path, link and size checks.
- `data/` is not in git; `data/raw.manifest.json` records every input by hash.
