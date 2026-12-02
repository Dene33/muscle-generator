import json
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from . import borrow, sources
from .borrow import Line, Params, Skeleton

STRATEGIES = ("copy", "bend", "vote", "oracle")
CONDITIONS = ("seen", "hidden")


def distance(a: np.ndarray, b: np.ndarray) -> float:
    gap = a - b
    known = ~np.isnan(gap)
    return float(np.sqrt((gap[known] ** 2).mean())) if known.any() else np.inf


def finite(value: float | None) -> float:
    return np.inf if value is None else value


def outcome(scored: dict) -> dict:
    return dict(
        **borrow.stats(scored["errors"]),
        same_region=float(scored["same"].mean()) if len(scored["same"]) else None,
        missing=scored["missing"] / scored["lines"] if scored["lines"] else None,
        reverse_median=borrow.stats(scored["reverse"])["median"],
        extra=scored["extra"],
    )


def relatives(target: str, pool: list[str], skeletons: dict[str, Skeleton]) -> tuple[str, list[str]]:
    group = skeletons[target].group
    levels = (
        (group, lambda d: skeletons[d].group == group),
        (sources.CLADE[group], lambda d: sources.CLADE[skeletons[d].group] == sources.CLADE[group]),
        ("any", lambda d: True),
    )
    return next((label, near) for label, test in levels if (near := [d for d in pool if test(d)]))


def predict(
    strategy: str, target: str, pool: list[str], table: dict, skeletons: dict[str, Skeleton], medians: dict
) -> tuple[str, list[Line]]:
    label, near = relatives(target, pool, skeletons)
    if strategy == "vote":
        return f"{len(near)} {label}", borrow.medoid([table[target, d]["bend"]["lines"] for d in near])
    if strategy == "oracle":
        best = min(pool, key=lambda d: (medians[target, d], d))
        return best, table[target, best]["bend"]["lines"]
    shape = skeletons[target].proportions()
    nearest = min(near, key=lambda d: (distance(shape, skeletons[d].proportions()), d))
    return nearest, table[target, nearest][strategy]["lines"]


def choices(results: list[dict], skeletons: dict[str, Skeleton], params: Params) -> tuple[dict, dict]:
    table = {(r["target"], r["donor"]): r for r in results}
    truth = {t: borrow.lines(skeletons[t]) for t in sorted({r["target"] for r in results})}
    scored = {
        (t, d, m): borrow.score(truth[t], r[m]["lines"], skeletons[t].femur)
        for (t, d), r in table.items()
        for m in borrow.METHODS
    }
    medians = {(t, d): finite(borrow.stats(scored[t, d, "bend"]["errors"])["median"]) for t, d in table}
    out = {}
    for fold, target in borrow.targets(params, skeletons):
        hide = borrow.hidden(params.folds[fold], skeletons)
        pools = dict(
            seen=[d for d in sorted(skeletons) if d != target],
            hidden=[d for d in sorted(skeletons) if d not in hide],
        )
        out[target] = dict(fold=fold, hidden_group=sorted(hide - {target}))
        for condition, pool in pools.items():
            out[target][condition] = dict(typical=float(np.median([medians[target, d] for d in pool])))
            for strategy in STRATEGIES:
                donor, predicted = predict(strategy, target, pool, table, skeletons, medians)
                result = outcome(borrow.score(truth[target], predicted, skeletons[target].femur))
                out[target][condition][strategy] = dict(donor=donor, **result)
    return out, scored


def folds(chosen: dict) -> dict:
    groups: dict[str, list[str]] = {}
    for target, entry in chosen.items():
        groups.setdefault(entry["fold"], []).append(target)
    groups["all"] = sorted(chosen)
    out = {}
    for fold, members in groups.items():
        out[fold] = {}
        for condition in CONDITIONS:
            out[fold][condition] = {}
            out[fold][condition]["typical"] = float(np.median([chosen[t][condition]["typical"] for t in members]))
            for name in STRATEGIES:
                picks = [chosen[t][condition][name] for t in members]
                out[fold][condition][name] = dict(
                    median=float(np.median([finite(p["median"]) for p in picks])),
                    same_region=float(np.mean([p["same_region"] for p in picks])),
                    missing=float(np.mean([p["missing"] for p in picks])),
                )
    return out


def summary(report: dict) -> dict:
    overall = report["folds"]["all"]
    out = dict(pairs=len(report["pairs"]), targets=len(report["choices"]))
    for condition in CONDITIONS:
        out[f"{condition}.typical.median"] = overall[condition]["typical"]
        for name in STRATEGIES:
            out[f"{condition}.{name}.median"] = overall[condition][name]["median"]
        for name in ("bend", "vote"):
            out[f"{condition}.{name}.same_region"] = overall[condition][name]["same_region"]
            out[f"{condition}.{name}.missing"] = overall[condition][name]["missing"]
    for fold, value in report["folds"].items():
        if fold != "all":
            for condition in CONDITIONS:
                for name in ("bend", "vote"):
                    out[f"fold.{fold}.{condition}.{name}"] = value[condition][name]["median"]
            out[f"fold.{fold}.hidden.oracle"] = value["hidden"]["oracle"]["median"]
    joints = [p["joint_error"] for p in report["pairs"]]
    out["joint_error_median"] = float(np.median(joints))
    out["joint_error_p90"] = float(np.percentile(joints, 90))
    out["contact_landmarks"] = sum(len(s["contacts"]) for s in report["skeletons"].values())
    return out


def build_report(results: list[dict], skeletons: dict[str, Skeleton], params: Params) -> dict:
    chosen, scored = choices(results, skeletons, params)
    return dict(
        skeletons={
            k: dict(
                group=s.group,
                living=s.living,
                femur_m=s.femur,
                proportions=s.proportions().round(4).tolist(),
                contacts=s.contacts,
            )
            for k, s in skeletons.items()
        },
        pairs=[
            dict(
                target=r["target"],
                donor=r["donor"],
                **{
                    m: {k: v for k, v in outcome(scored[r["target"], r["donor"], m]).items() if k != "extra"}
                    for m in borrow.METHODS
                },
                fit_error=r["bend"]["fit_error"],
                joint_error=r["bend"]["joint_error"],
            )
            for r in results
        ],
        choices=chosen,
        folds=folds(chosen),
    )


def run(params: Params, legs: Path, out: Path, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    skeletons = borrow.skeletons(legs, params)
    log("skeletons", len(skeletons), "targets", len(borrow.targets(params, skeletons)))
    results = borrow.pairs(skeletons, params)
    log("pairs", len(results))
    report = build_report(results, skeletons, params)
    (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    donor_map(report, out / "donors.png")
    return report


RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, MUTED = "#333333", "#666666"


def donor_map(report: dict, out: Path, ceiling: float = 0.4) -> None:
    skeletons, chosen = report["skeletons"], report["choices"]
    groups = list(sources.CLADE)
    folds_seen = list(dict.fromkeys(c["fold"] for c in chosen.values()))
    donors = sorted(skeletons, key=lambda k: (groups.index(skeletons[k]["group"]), k))
    targets = sorted(chosen, key=lambda t: (folds_seen.index(chosen[t]["fold"]), t))
    grid = np.full((len(targets), len(donors)), np.nan)
    for p in report["pairs"]:
        value = p["bend"]["median"]
        grid[targets.index(p["target"]), donors.index(p["donor"])] = np.nan if value is None else value * 100
    colours = LinearSegmentedColormap.from_list("blue", RAMP)
    colours.set_over(RAMP[-1])
    colours.set_bad("#d9d9d9")
    figure = Figure(figsize=(15, 7.5), dpi=150, layout="constrained")
    ax = figure.add_subplot()
    image = ax.imshow(grid, cmap=colours, vmin=0, vmax=ceiling * 100, aspect="auto", interpolation="nearest")
    for i, t in enumerate(targets):
        for j, d in enumerate(donors):
            if d == t:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, color="white"))
            elif d in chosen[t]["hidden_group"]:
                ax.add_patch(Rectangle((j - 0.42, i - 0.42), 0.84, 0.84, fill=False, lw=1, ec="#c0392b"))
    for edge in np.flatnonzero(np.diff([groups.index(skeletons[d]["group"]) for d in donors])):
        ax.axvline(edge + 0.5, color="white", lw=3)
    for edge in np.flatnonzero(np.diff([folds_seen.index(chosen[t]["fold"]) for t in targets])):
        ax.axhline(edge + 0.5, color="white", lw=3)
    ax.set_xticks(range(len(donors)), donors, rotation=70, ha="right", fontsize=7, color=INK)
    ax.set_yticks(range(len(targets)), [f"{t} ({chosen[t]['fold']})" for t in targets], fontsize=8, color=INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("donor: primates | other mammals | birds | crocodiles | extinct archosaurs | frog", color=MUTED)
    ax.set_title(
        "Error when one donor's muscles are carried onto each target (bend): median distance, % of target femur length."
        "\nRed outline: donor is in the target's hidden fold. Grey: donor has no match for half or more of the ends.",
        fontsize=10,
        color=INK,
        loc="left",
    )
    bar = figure.colorbar(image, ax=ax, extend="max", fraction=0.02, pad=0.01)
    bar.set_label("% of femur length", color=INK)
    bar.outline.set_visible(False)
    figure.savefig(out)
