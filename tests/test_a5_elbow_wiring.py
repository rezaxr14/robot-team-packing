"""Wiring test for ops/a5_newton_push.elbow_push with a fake plant (no Newton): scoring switches only on approvals.json."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    try:                                    # CPU sandbox without torch: the harness only needs the name at import
        import torch  # noqa: F401
    except ModuleNotFoundError:
        from unittest.mock import MagicMock
        sys.modules["torch"] = MagicMock()
    spec = importlib.util.spec_from_file_location("a5_newton_push", ROOT / "ops" / "a5_newton_push.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["a5_newton_push"] = mod
    spec.loader.exec_module(mod)
    return mod


class FakePlant:
    """EE deflection = F_task/K during the push (spring-consistent), then recovers."""
    dt = 0.01

    def __init__(self, k, f_lin):
        self.k, self.f_lin, self.profile = k, f_lin, "free_motion"
        self.arm = SimpleNamespace(cfg=SimpleNamespace(profile="free_motion"))
        self.p0 = np.zeros(3)
        self.q_home = np.zeros(7)
        self.state0 = SimpleNamespace(body_q=SimpleNamespace(numpy=lambda: np.zeros((12, 7))))
        self.last = {}

    def reset(self):
        pass

    def task_wrench_from_body_dynamic(self, f, body_id):
        self.last["f"] = np.asarray(f)
        return np.array([self.f_lin, 0, 0, 0, 0, 0.0])

    task_wrench_from_body = task_wrench_from_body_dynamic

    def tick(self, f_ext, plan, body_id, body_wrench=None, **kw):
        pushing = np.linalg.norm(f_ext) > 0
        d = self.f_lin / self.k if pushing else 0.0
        self.last["kw"] = kw
        return {"pos": np.array([d, 0, 0]), "body_pos": np.tile([0.02 if pushing else 0, 0, 0], (12, 1)),
                "q": np.zeros(7)}


def test_original_scoring_without_approval(tmp_path, monkeypatch):
    mod = _load()
    monkeypatch.setattr(mod, "ROOT", tmp_path)                       # no configs/approvals.json
    r = mod.elbow_push(FakePlant(500.0, 10.0), 5, "link4", 10.0, push_s=0.1, recover_s=0.1)
    assert r["criterion"].startswith("original")
    assert r["pass"] is False and r["diagnostic_v2_pass"] is True    # 20 mm spring-consistent vs 15 mm


def test_v2_scoring_only_with_user_entry(tmp_path, monkeypatch):
    mod = _load()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "approvals.json").write_text(json.dumps({"D-79": "user, 2026-11-28, quote"}))
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    r = mod.elbow_push(FakePlant(500.0, 10.0), 5, "link4", 10.0, push_s=0.1, recover_s=0.1)
    assert r["criterion"].startswith("D-79") and r["pass"] is True
    assert "ee_error_v2" in r["checks"]


def test_direction_and_estimator_passthrough(tmp_path, monkeypatch):
    mod = _load()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    p = FakePlant(500.0, 0.4)
    r = mod.elbow_push(p, 5, "link4", 10.0, push_s=0.1, recover_s=0.1, direction=(0, 1, 0),
                       use_estimate=True, noise_n=0.5)
    np.testing.assert_allclose(p.last["f"][:3], [0, 10.0, 0])
    assert p.last["kw"]["use_estimate"] is True and p.last["kw"]["noise_n"] == 0.5
    assert r["direction"] == [0.0, 1.0, 0.0] and r["pass"] is True    # 0.8 mm <= 15 mm


def test_elbow_row_uses_estimator_only_when_approved(tmp_path, monkeypatch):
    mod = _load()
    seen = []

    def fake_push(h, body_id, body_name, F, **kw):
        seen.append(kw.get("use_estimate", False))
        ck = {"ee_error_le_15mm": True, "link_yielded": True, "ee_return_le_5mm": True}
        d = {"flange_equivalent_force_N": 1.0, "max_link_displacement_m": 0.02, "max_ee_error_during_push_m": 0.001,
             "final_ee_error_after_recovery_m": 0.0, "final_posture_error_rad": 0.0, "null_return_time_s": 1.0,
             "checks": ck, "pass": True, "profile": "grasp", "k_lin_N_per_m": 500.0}
        return d

    monkeypatch.setattr(mod, "elbow_push", fake_push)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    mod.elbow_row(object(), both_mappings=False)
    assert not any(seen)
    seen.clear()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "approvals.json").write_text(json.dumps({"D-79": "user"}))
    mod.elbow_row(object(), both_mappings=False)
    assert seen and all(seen)
