"""CI gate: fail when smoke field accuracy drops by more than N points, or a new silent error appears on a
critical field, compared with the last release's baseline."""

from __future__ import annotations

import json
from pathlib import Path

from gstract.eval.runner import load_run
from gstract.settings import REPO_ROOT


def _baseline_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() or path.exists() else REPO_ROOT / p


def check_gate(run: str, baseline: str, max_drop_points: float = 2.0, dataset: str = "smoke") -> tuple[bool, list[str]]:
    summary = load_run(run)
    bpath = _baseline_path(baseline)
    if not bpath.exists():
        return False, [f"no baseline at {bpath}; create one with `gstract gate --run {run} --write-baseline`"]
    base = json.loads(bpath.read_text(encoding="utf-8"))
    ok, lines = True, [f"run {summary['run_id']} vs baseline {base.get('run_id', '?')} ({base.get('git_sha', '?')[:7]})"]
    jobs = {(j["dataset"], j["policy"]): j for j in summary["jobs"]}
    compared = 0
    for pol, b in base["policies"].items():
        j = jobs.get((dataset, pol))
        if j is None:
            lines.append(f"  {pol}: not in this run (skipped)")
            continue
        compared += 1
        m = j["metrics"]
        acc, bacc = (m["field_accuracy"] or 0) * 100, b["field_accuracy"] * 100
        drop = bacc - acc
        new_silent = sorted(set(m["silent_critical"]) - set(b.get("silent_critical", [])))
        status = "PASS"
        if drop > max_drop_points:
            ok, status = False, "FAIL"
            lines.append(f"  {pol}: field accuracy {acc:.2f}% vs {bacc:.2f}% (drop {drop:.2f} > {max_drop_points})")
        if new_silent:
            ok, status = False, "FAIL"
            lines.append(f"  {pol}: {len(new_silent)} new silent error(s) on critical fields: {', '.join(new_silent[:10])}")
        lines.append(f"  {pol}: {status} (accuracy {acc:.2f}%, baseline {bacc:.2f}%, "
                     f"silent critical {len(m['silent_critical'])} vs {len(b.get('silent_critical', []))})")
    if not compared:  # a gate that compared nothing must not pass
        ok = False
        lines.append(f"  FAIL: the run has no {dataset} results for any baseline policy "
                     f"({', '.join(base['policies'])})")
    return ok, lines


def write_baseline(run: str, baseline: str, dataset: str = "smoke") -> Path:
    summary = load_run(run)
    pols = {j["policy"]: {"field_accuracy": j["metrics"]["field_accuracy"],
                          "silent_critical": j["metrics"]["silent_critical"]}
            for j in summary["jobs"] if j["dataset"] == dataset}
    if not pols:
        raise ValueError(f"run {run} has no {dataset} results")
    out = _baseline_path(baseline)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run_id": summary["run_id"], "git_sha": summary["provenance"]["git"]["sha"],
                               "dataset": dataset,
                               "dataset_version": summary["provenance"]["datasets"].get(dataset, {}).get("version"),
                               "policies": pols}, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out
