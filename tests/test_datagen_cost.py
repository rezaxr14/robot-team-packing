import pytest

from rtp import datagen_cost as dc


def _entry(models, accepted=None, quarantined=0):
    return {"accepted": accepted if accepted is not None else sum(m["episodes"] for m in models.values()),
            "quarantined": quarantined, "models": models}


def _m(ep, ok, cost, pt=1000, ct=500):
    return {"episodes": ep, "success": ok, "cost_usd": cost, "prompt_tokens": pt * ep, "completion_tokens": ct * ep}


def test_measured_cost_is_used_and_labelled():
    per = dc.per_model([_entry({"claude-haiku-5-5": _m(10, 4, 0.50)}), _entry({"claude-haiku-5-5": _m(10, 6, 0.30)})])
    h = per["claude-haiku-5-5"]
    assert h["cost_source"] == "measured_cost" and h["cost_per_episode_usd"] == pytest.approx(0.04)
    assert h["success_rate"] == 0.5
    cps = dc.cost_per_success(h)
    assert cps["point"] == pytest.approx(0.08) and cps["low"] < cps["point"] < cps["high"]


def test_unknown_cost_falls_back_to_tokens_times_indicative_and_says_so():
    per = dc.per_model([_entry({"gpt-5.6-luna": _m(10, 5, None, pt=2000, ct=1000)})])
    m = per["gpt-5.6-luna"]
    assert m["cost_source"] == "tokens_x_indicative"
    assert m["cost_per_episode_usd"] == pytest.approx((2000 * 0.2 + 1000 * 1.2) / 1e6)


def test_partial_known_cost_uses_only_the_known_shards():
    per = dc.per_model([_entry({"claude-haiku-5-5": _m(10, 5, 1.0)}), _entry({"claude-haiku-5-5": _m(30, 5, None)})])
    m = per["claude-haiku-5-5"]
    assert m["cost_source"] == "measured_cost" and m["cost_per_episode_usd"] == pytest.approx(0.1)
    assert m["episodes"] == 40


def test_unlisted_model_without_cost_is_no_data_and_project_does_not_invent():
    per = dc.per_model([_entry({"mystery-model": _m(5, 1, None)})])
    assert per["mystery-model"]["cost_source"] == "no_data"
    proj = dc.project(per, {"mystery-model": 100, "claude-haiku-5-5": 50})
    assert proj["complete"] is False and proj["total_usd_priced_only"] == 0.0
    assert proj["rows"]["claude-haiku-5-5"]["source"] == "no_data"


def test_project_and_episode_counts():
    per = dc.per_model([_entry({"claude-haiku-5-5": _m(100, 20, 4.0)})])
    proj = dc.project(per, {"claude-haiku-5-5": 250})
    assert proj["rows"]["claude-haiku-5-5"]["usd"] == pytest.approx(10.0) and proj["complete"] is True
    need = dc.episodes_for_successes(per["claude-haiku-5-5"], 100)
    assert need["point"] == 500 and need["pessimistic"] > need["point"]


def test_quarantine_share_is_reported():
    per = dc.per_model([_entry({"claude-haiku-5-5": _m(9, 3, 0.9)}, quarantined=1)])
    assert per["_ledger"]["quarantine_share"] == pytest.approx(0.1)


def test_zero_success_has_no_cost_per_success():
    per = dc.per_model([_entry({"claude-haiku-5-5": _m(10, 0, 0.5)})])
    assert dc.cost_per_success(per["claude-haiku-5-5"])["point"] is None
    assert dc.episodes_for_successes(per["claude-haiku-5-5"], 10)["point"] is None
