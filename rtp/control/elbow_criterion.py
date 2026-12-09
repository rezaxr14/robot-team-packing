"""A5 elbow_push scoring and the dynamically consistent task wrench (pure numpy, CPU-testable).

Two scorings exist for one measured cell:

* ORIGINAL (in force): end-effector error <= 15 mm, link yielded > 1 mm, post-recovery <= 5 mm.
* D-79 v2 (PROPOSED; in force only when ``configs/approvals.json`` has a ``D-79`` entry):
  the EE error passes if it is <= 15 mm OR within +-``tol`` (the existing 10 % steady-deflection
  tolerance) of the deflection the task spring must produce for the wrench it was handed,
  ``|F_task| / K_lin``; the link-yield and post-recovery checks are unchanged.

Why v2 exists (MODEL, see reports/a5_elbow_model.json): an in-plane push on link 4/6 maps almost
entirely into the task space (10 N on link 6 -> 10 N at the flange -> 20 mm at 500 N/m), so 15 mm is
unreachable by design, while an out-of-plane (swivel) push on link 4 maps to ~0.4 N and the 15 mm
bound is meaningful there. Nothing here changes a bound; ``score_elbow_cell(v2=False)`` is the original.
"""
from __future__ import annotations

import numpy as np

EE_BOUND_M = 0.015
RETURN_BOUND_M = 0.005
LINK_YIELD_MIN_M = 0.001
SPRING_TOL = 0.10          # same +-10 % as steady_deflection (docs/AGENT_RUNBOOK.md A5)


def task_wrench_dynamic(J_f, M, J_b, f_body) -> np.ndarray:
    """Khatib task wrench ``Lambda J M^-1 tau_ext`` for a wrench ``f_body`` on a link (6-vector)."""
    J_f = np.asarray(J_f, float)
    J_b = np.asarray(J_b, float)
    M = np.asarray(M, float)
    Minv = np.linalg.inv(0.5 * (M + M.T))
    tau = J_b.T @ np.asarray(f_body, float)
    lam = np.linalg.inv(J_f @ Minv @ J_f.T)
    return lam @ J_f @ Minv @ tau


def expected_deflection_m(f_task_lin_n: float, k_lin: float) -> float:
    return float(f_task_lin_n) / float(k_lin)


def score_elbow_cell(*, ee_err_m, f_task_lin_n, k_lin, link_disp_m, final_ee_m, v2: bool,
                     bound_m: float = EE_BOUND_M, tol: float = SPRING_TOL) -> dict:
    """Return ``{"checks": gating checks, "pass": bool, "expected_deflection_m", "spring_consistent"}``."""
    exp = expected_deflection_m(f_task_lin_n, k_lin)
    ok15 = ee_err_m is not None and ee_err_m <= bound_m
    spring = (ee_err_m is not None and exp > 0.0 and abs(ee_err_m - exp) <= tol * exp)
    checks = {
        "link_yielded": link_disp_m is not None and link_disp_m > LINK_YIELD_MIN_M,
        "ee_return_le_5mm": final_ee_m is not None and final_ee_m <= RETURN_BOUND_M,
    }
    if v2:
        checks["ee_error_v2"] = bool(ok15 or spring)
    else:
        checks["ee_error_le_15mm"] = bool(ok15)
    checks = {k: bool(v) for k, v in checks.items()}
    return {"checks": checks, "pass": all(checks.values()), "expected_deflection_m": exp,
            "spring_consistent": bool(spring), "le_15mm": bool(ok15)}
