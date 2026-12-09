"""A7 aggregator: only compliant, in-window, unique-seed trials count (no tuning-split or probe-seed evidence)."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mod(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("a7_regression_physical", ROOT / "ops" / "a7_regression_physical.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["a7_regression_physical"] = m
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "ROOT", tmp_path)
    return m


def _write(m, skill, name, seed, result="PASS", controller="NewtonCompliantArm+supervisor"):
    d = m.trials_dir(skill)
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps({"seed": seed, "result": result, "controller": controller}))


def _agg(m, capsys):
    m.aggregate()
    capsys.readouterr()
    return json.loads((m.ROOT / "reports" / "skill_regression_scripted.json").read_text())["per_skill"]


def test_only_window_unique_compliant_trials_count(tmp_path, monkeypatch, capsys):
    m = _mod(tmp_path, monkeypatch)
    for s in range(0, 5):
        _write(m, "place", f"s{s}.json", s)                            # probe / held-out seeds
    for s in range(100000, 100004):
        _write(m, "place", f"s{s}.json", s)                            # counted
    _write(m, "place", "s900001.json", 900001)                         # tuning split
    _write(m, "place", "s_dup.json", 100000)                             # same seed again
    _write(m, "place", "s_servo.json", 100010, controller="MjcfPositionServo")
    _write(m, "place", "s_bad.json", None)
    ps = _agg(m, capsys)["place"]
    assert ps["n"] == 4 and ps["passed"] == 4
    assert ps["excluded_seed_window"] == 5 + 1 + 1                     # 0..4, 900001, None
    assert ps["excluded_duplicate_seed"] == 1
    assert ps["excluded_noncompliant"] == 1
    assert ps["seed_window"] == [100000, 900000]


def test_configured_tuning_start_is_the_upper_bound(tmp_path, monkeypatch, capsys):
    m = _mod(tmp_path, monkeypatch)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "arm_cert.yaml").write_text("tuning_seeds_min: 500000\n")
    _write(m, "place", "s_a.json", 499999)
    _write(m, "place", "s_b.json", 500000)
    ps = _agg(m, capsys)["place"]
    assert ps["n"] == 1 and ps["excluded_seed_window"] == 1


def test_run_refuses_graded_seeds_outside_window(tmp_path, monkeypatch, capsys):
    m = _mod(tmp_path, monkeypatch)
    assert m.run("place", 10, 0, 0.5, True) == 1                      # held-out/probe seeds
    assert m.run("place", 10, 899995, 0.5, True) == 1                 # runs into the tuning split
    assert "SEED_WINDOW" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()                        # nothing was started
