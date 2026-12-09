#!/usr/bin/env python3
"""A7 physical regression driver / aggregator (no stand-in, SIM evidence only).

Each skill needs >= 200 seeded Newton trials (`configs/arm_cert.yaml`). `run` invokes the
skill's graded trial script once per seed; `aggregate` merges the per-skill trial reports into
`reports/skill_regression_scripted.json`, the file the mechanical step gate reads. Missing or
ungraded skills are recorded with an explicit reason, never as PASS.

    python ops/a7_regression_physical.py run --skill grasp --seeds 200
    python ops/a7_regression_physical.py aggregate

Evidence class: SIM (each trial is a real Newton step). No result is invented here.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from typing import Optional
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rtp.stats import wilson  # noqa: E402

SKILLS = ("grasp", "place", "release", "retreat", "weigh", "handover", "push_aside")
DRIVERS = {
    "grasp": ("ops/a7_s2_lift_v2.py", ("--rule",)),
    "place": ("ops/a7_s4_place.py", ()),
    "weigh": ("ops/a7_s5_weigh.py", ()),
    "release": ("ops/a7_s7_release_retreat.py", ("--skill", "release")),
    "retreat": ("ops/a7_s7_release_retreat.py", ("--skill", "retreat")),
    "handover": ("ops/a7_s6_handover.py", ("--variant", "handover")),
    "push_aside": ("ops/a7_s6_handover.py", ("--variant", "push_aside")),
}
MIN_TRIALS = 200
MIN_RATE = 0.90

# Graded trials live in ONE seed window: [EVAL_START, tuning_seeds_min).  Seeds below EVAL_START are probes and the
# held-out namespace (rtp/seeds.py), seeds >= tuning_seeds_min are the tuning split (configs/arm_cert.yaml); neither
# may ever count as certification evidence, and one seed counts once.
EVAL_START = 100000
TUNING_DEFAULT = 900000


def tuning_start() -> int:
    try:
        import yaml
        v = yaml.safe_load((ROOT / "configs" / "arm_cert.yaml").read_text()).get("tuning_seeds_min")
        return int(v) if v is not None else TUNING_DEFAULT
    except Exception:  # noqa: BLE001
        return TUNING_DEFAULT


# The grasp trials evaluated under the single lift rule live apart from the earlier
# mixed-command exploration, which never counts as a rung result.
TRIAL_DIR_OVERRIDE = {"grasp": "grasp_rule"}

# A number only counts if the arm was driven through the A5 supervisor.  The other six
# skill scripts still use the MJCF position servos, so they cannot be graded until their
# bridge exists; asking for a compliant run there is an error, never a silent servo run.
COMPLIANT_TAG = "NewtonCompliantArm"
COMPLIANT_READY = {"grasp", "place"}


def trials_dir(skill: str) -> Path:
    return ROOT / "reports" / "a7_physical" / TRIAL_DIR_OVERRIDE.get(skill, skill)


def run(skill: str, seeds: int, start: Optional[int], mass: float, compliant: bool = False,
        probe: bool = False) -> int:
    lo, hi = EVAL_START, tuning_start()
    start = lo if start is None else start
    if not probe and not (lo <= start and start + seeds <= hi):
        print(f"SEED_WINDOW: graded trials must use seeds in [{lo}, {hi}); got [{start}, {start + seeds}). "
              f"Use --probe for ungraded probes; nothing run", file=sys.stderr)
        return 1
    if skill not in DRIVERS:
        print(f"NO_DRIVER for {skill}; no trials run", file=sys.stderr)
        return 1
    if compliant and skill not in COMPLIANT_READY:
        print(f"NO_COMPLIANT_DRIVER for {skill}: the script drives MJCF position servos, "
              f"so a compliant cert number is impossible; no trials run", file=sys.stderr)
        return 1
    script, extra = DRIVERS[skill]
    out_dir = trials_dir(skill)
    if probe:
        out_dir = out_dir.parent / f"{out_dir.name}_probe"          # never read by aggregate()
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in range(start, start + seeds):
        out = out_dir / f"s{seed}.json"
        if out.exists() and json.loads(out.read_text()).get("result") == "PASS":
            continue
        cmd = [sys.executable, str(ROOT / script), "--seed", str(seed), "--mass", str(mass),
               "--out", str(out), *extra]
        if compliant:
            cmd.append("--compliant")
        subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    return 0


def aggregate() -> int:
    per_skill, cases = {}, {}
    for skill in SKILLS:
        files = sorted(trials_dir(skill).glob("s*.json"))
        recs = []
        for f in files:
            try:
                recs.append(json.loads(f.read_text()))
            except Exception:  # noqa: BLE001
                pass
        n_reports = len(recs)
        # Only trials that actually ran through the A5 supervisor count.  The gate reads
        # `n`/`passed`, so a servo report in the same directory can never inflate them.
        recs = [r for r in recs if str(r.get("controller", "")).startswith(COMPLIANT_TAG)]
        n_compliant = len(recs)
        w_lo, w_hi = EVAL_START, tuning_start()
        in_window = [r for r in recs if isinstance(r.get("seed"), int) and not isinstance(r.get("seed"), bool)
                     and w_lo <= r["seed"] < w_hi]
        seen, uniq = set(), []
        for r in in_window:
            if r["seed"] not in seen:
                seen.add(r["seed"])
                uniq.append(r)
        excluded_seed = n_compliant - len(in_window)
        excluded_dup = len(in_window) - len(uniq)
        recs = uniq
        n = len(recs)
        k = sum(r.get("result") == "PASS" for r in recs)
        lo, hi = wilson(k, n) if n else (0.0, 0.0)
        per_skill[skill] = {"n": n, "passed": k, "rate": k / n if n else 0.0,
                            "wilson95": [lo, hi],
                            "n_reports": n_reports,
                            "excluded_noncompliant": n_reports - n_compliant,
                            "excluded_seed_window": excluded_seed, "excluded_duplicate_seed": excluded_dup,
                            "seed_window": [w_lo, w_hi],
                            "graded": n >= MIN_TRIALS and k / n >= MIN_RATE if n else False}
        cases[skill] = {"rate": per_skill[skill]["rate"], "passed": per_skill[skill]["graded"],
                        "tags": [skill]}
    total_n = sum(v["n"] for v in per_skill.values())
    total_k = sum(v["passed"] for v in per_skill.values())
    report = {
        "step": "A7 physical skill regression",
        "evidence_class": "SIM",
        "compliant_controller_required": COMPLIANT_TAG,
        "kind": "newton_physical",
        "scope": "graded per-skill Newton trials; missing/ungraded skills are not counted as PASS",
        # Gate contract: `trials` = minimum trials for ANY skill, `passed` = number of
        # skills that meet their own >=200 trials and >=90% rate, `total` = 7 skills.
        # Reporting raw trial totals here made 196 passes / 7 skills read as a false DONE.
        "trials": min(v["n"] for v in per_skill.values()),
        "passed": sum(v["graded"] for v in per_skill.values()), "total": len(SKILLS),
        "trial_totals": {"all": total_n, "pass": total_k},
        "per_skill": per_skill, "cases": cases,
        "checks": {"all_skills_graded": all(v["graded"] for v in per_skill.values()),
                   "min_trials_per_skill": all(v["n"] >= MIN_TRIALS for v in per_skill.values())},
    }
    report["result"] = "PASS" if all(report["checks"].values()) else "FAIL"
    out = ROOT / "reports" / "skill_regression_scripted.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"result": report["result"], "trials": report["trials"],
                      "passed": report["passed"], "total": report["total"],
                      "trial_totals": report["trial_totals"], "per_skill": {k: (v["n"], v["passed"]) for k, v in per_skill.items()}},
                     indent=2))
    return 0 if report["result"] == "PASS" else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--skill", required=True, choices=SKILLS)
    r.add_argument("--seeds", type=int, default=200)
    r.add_argument("--start", type=int, default=None, help=f"first seed (default {EVAL_START}; graded runs must stay in the window)")
    r.add_argument("--probe", action="store_true", help="ungraded probe: any seed, written to <skill>_probe/")
    r.add_argument("--mass", type=float, default=0.5)
    r.add_argument("--compliant", action="store_true",
                   help="drive the arm through NewtonCompliantArm (required for a cert number)")
    sub.add_parser("aggregate")
    a = ap.parse_args()
    return run(a.skill, a.seeds, a.start, a.mass, a.compliant, a.probe) if a.cmd == "run" else aggregate()


if __name__ == "__main__":
    raise SystemExit(main())
