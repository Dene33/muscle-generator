import collections
import json
import re
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from .sides import LEFT_BODY, LEFT_MUSCLE, RIGHT_BODY

LABELS = [
    ("shank", r"tibiotars"),
    ("toes", r"toe|digit|phal|pes_?d|mtp|claw|ungu|hallux"),
    ("foot", r"foot|pes|meta|tmet|tarsometa|hock|calc|talus|tars|midfoot|cannon"),
    ("patella", r"patel"),
    ("femur", r"femur|thigh|upper_leg"),
    ("shank", r"tib|shank|crus|lower_leg|leg|fib|tibiotarsus|gaskin"),
    ("pelvis", r"pelv|hip|ilium|isch|pubis|sacr|body|torso|trunk|spine|lumbar|back|abdomen|tail|caud"),
]


def label(body: str) -> str:
    return next((name for name, pattern in LABELS if re.search(pattern, body, re.I)), "other")


@dataclass
class PathPoint:
    bone: str
    local: list[float]
    world: list[float]
    conditional: bool


@dataclass
class Dof:
    coordinate: str
    rotation: bool
    axis: list[float]
    axis_world: list[float] | None = None
    range: list[float] | None = None
    default: float | None = None
    locked: bool | None = None


@dataclass
class Joint:
    name: str
    parent: str | None
    child: str
    type: str
    origin: list[float]
    dofs: list[Dof]


@dataclass
class Muscle:
    name: str
    path: list[PathPoint]
    max_force: float | None = None
    optimal_fiber_length: float | None = None
    tendon_slack_length: float | None = None
    pennation: float | None = None
    wraps: list[str] = field(default_factory=list)
    record: str | None = None
    record_confidence: str | None = None
    record_note: str | None = None
    origin_off: float | None = None
    insertion_off: float | None = None


@dataclass
class Bone:
    name: str
    label: str
    parent: str | None
    mesh: str | None
    frame: list[list[float]] | None


@dataclass
class Leg:
    id: str
    species: str
    group: str
    living: bool
    reconstruction: bool
    functional_groups: bool
    licence: str
    source: str
    file: str
    note: str
    units: str
    side: str
    pose: str
    bones: list[Bone]
    joints: list[Joint]
    muscles: list[Muscle]

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def load(cls, path: Path) -> "Leg":
        raw = json.loads(Path(path).read_text())
        raw["bones"] = [Bone(**b) for b in raw["bones"]]
        raw["joints"] = [Joint(**{**j, "dofs": [Dof(**d) for d in j["dofs"]]}) for j in raw["joints"]]
        raw["muscles"] = [Muscle(**{**m, "path": [PathPoint(**p) for p in m["path"]]}) for m in raw["muscles"]]
        return cls(**{f.name: raw[f.name] for f in fields(cls)})


@dataclass
class Model:
    bodies: list[str]
    parent: dict[str, str]
    joints: list[Joint]
    muscles: list[Muscle]
    meshes: dict[str, list[tuple[np.ndarray, np.ndarray]]]
    world: dict[str, np.ndarray]


def right_leg(model: Model, femur_hint: str | None = None) -> tuple[str, list[str], list[Muscle]]:
    children = collections.defaultdict(list)
    for child, parent in model.parent.items():
        children[parent].append(child)
    femurs = [b for b in model.bodies if label(b) == "femur" and not LEFT_BODY.search(b)]
    if femur_hint:
        femurs = [b for b in femurs if re.search(femur_hint, b, re.I)] or femurs
    if not femurs:
        raise ValueError("no right femur among " + ", ".join(model.bodies))
    proximal = [b for b in femurs if label(model.parent.get(b, "")) != "femur"] or femurs
    femur = sorted(proximal, key=lambda b: (not RIGHT_BODY.search(b), len(b)))[0]
    leg, stack = set(), [femur]
    while stack:
        body = stack.pop()
        leg.add(body)
        stack += children.get(body, [])
    keep = [
        m
        for m in model.muscles
        if any(p.bone in leg for p in m.path)
        and not any(LEFT_BODY.search(p.bone) and p.bone not in leg for p in m.path)
        and not LEFT_MUSCLE.search(m.name)
    ]
    used = {p.bone for m in keep for p in m.path}
    pelvis = model.parent.get(femur)
    bones = sorted(leg | used | ({pelvis} if pelvis else set()))
    return femur, bones, keep


def mirror_x(model: Model, rename: dict[str, str], drop: set[str], muscle_prefix: str) -> Model:
    flip = np.diag([-1.0, 1, 1])

    def ren(body: str) -> str:
        return rename.get(body, body)

    def mirror(point) -> list[float]:
        return (flip @ np.asarray(point)).tolist()

    joints = [
        replace(
            j,
            child=ren(j.child),
            parent=ren(j.parent) if j.parent else None,
            origin=mirror(j.origin),
            dofs=[replace(d, axis_world=(-flip @ np.asarray(d.axis_world)).tolist()) for d in j.dofs],
        )
        for j in model.joints
        if j.child not in drop
    ]
    muscles = []
    for m in model.muscles:
        path = [replace(p, bone=ren(p.bone), world=mirror(p.world)) for p in m.path]
        muscles.append(replace(m, name=re.sub(f"^{muscle_prefix}", "", m.name) + "_r", path=path))
    world = {}
    for body, frame in model.world.items():
        if body in drop:
            continue
        frame = np.array(frame)
        frame[:3, :3] = flip @ frame[:3, :3] @ flip
        frame[:3, 3] = flip @ frame[:3, 3]
        world[ren(body)] = frame
    return Model(
        bodies=[ren(b) for b in model.bodies if b not in drop],
        parent={ren(c): ren(p) for c, p in model.parent.items() if c not in drop},
        joints=joints,
        muscles=muscles,
        meshes={
            ren(b): [((flip @ v.T).T, f[:, ::-1]) for v, f in meshes]
            for b, meshes in model.meshes.items()
            if b not in drop
        },
        world=world,
    )
