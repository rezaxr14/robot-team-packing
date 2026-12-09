import numpy as np
import pytest

from rtp.control.elbow_criterion import score_elbow_cell, task_wrench_dynamic


def _cell(ee, f, link=0.05, ret=0.001, v2=False, k=500.0):
    return score_elbow_cell(ee_err_m=ee, f_task_lin_n=f, k_lin=k, link_disp_m=link, final_ee_m=ret, v2=v2)


def test_original_is_15mm_only():
    assert _cell(0.0197, 10.0)["pass"] is False          # measured link-6 10 N, spring-consistent
    assert _cell(0.0008, 0.39)["pass"] is True           # swivel push, EE barely moves
    assert "ee_error_le_15mm" in _cell(0.01, 1.0)["checks"]


def test_v2_accepts_spring_consistent_and_rejects_double_stiffness_error():
    assert _cell(0.0197, 10.0, v2=True)["pass"] is True          # 20 mm expected, 19.7 measured
    assert _cell(0.0400, 10.0, v2=True)["pass"] is False         # 2x the spring prediction
    assert _cell(0.0100, 10.0, v2=True)["pass"] is True          # stiffer than predicted but <= 15 mm
    assert "ee_error_v2" in _cell(0.01, 1.0, v2=True)["checks"]


def test_v2_does_not_excuse_yield_or_recovery():
    assert _cell(0.0197, 10.0, link=0.0005, v2=True)["pass"] is False
    assert _cell(0.0197, 10.0, ret=0.006, v2=True)["pass"] is False
    assert _cell(None, 10.0, v2=True)["pass"] is False


def test_v2_boundary_ten_percent():
    assert _cell(0.022, 10.0, v2=True)["pass"] is True           # +10 %
    assert _cell(0.0221, 10.0, v2=True)["pass"] is False
    assert _cell(0.0221, 0.0, v2=True)["pass"] is False          # no told wrench -> only 15 mm clause


def test_dynamic_wrench_flange_push_is_identity():
    rng = np.random.default_rng(0)
    J = rng.normal(size=(6, 7))
    A = rng.normal(size=(7, 7))
    M = A @ A.T + 7 * np.eye(7)
    f = rng.normal(size=6)
    np.testing.assert_allclose(task_wrench_dynamic(J, M, J, f), f, atol=1e-9)


def test_dynamic_wrench_ignores_dynamically_consistent_null_torque():
    rng = np.random.default_rng(1)
    J = rng.normal(size=(6, 7))
    A = rng.normal(size=(7, 7))
    M = A @ A.T + 7 * np.eye(7)
    Minv = np.linalg.inv(M)
    lam = np.linalg.inv(J @ Minv @ J.T)
    tau0 = rng.normal(size=7)
    tau_null = tau0 - J.T @ lam @ J @ Minv @ tau0
    # a push whose generalized torque is J_b^T f with J_b = [I6 | 0] and an extra null torque on joint 7:
    Jb = np.hstack([np.eye(6), np.zeros((6, 1))])
    f = rng.normal(size=6)
    base = task_wrench_dynamic(J, M, Jb, f)
    # adding a null-space torque component must not change the task wrench
    tau = Jb.T @ f + tau_null
    np.testing.assert_allclose(lam @ J @ Minv @ tau, base, atol=1e-9)
