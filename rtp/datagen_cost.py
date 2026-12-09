"""Datagen cost model driven by the ingest ledger (measured), never by a hand-typed estimate.

Per model the ledger (``runs/datagen/ledger.jsonl``, one entry per ingested shard) holds accepted episodes, successes,
prompt/completion tokens and ``cost_usd`` (None when any record of the shard had no ``usage.cost``). This module turns that into
cost per episode and cost per VERIFIED success, and projects a plan. Every number carries its source:

* ``measured_cost``      : cost_usd from shards whose cost was known (true Kaggle spend, hidden reasoning included);
* ``tokens_x_indicative``: measured tokens x the indicative $/Mtok below (a user-supplied price list, NOT measured);
* ``no_data``            : the model has no ingested episodes; nothing is invented.

Quarantined records are not in the ledger's episodes and are not priced here (their spend is real but unlogged per model);
``quarantine_share`` is reported so the gap is visible.
"""
from __future__ import annotations

import math
from collections import defaultdict

from rtp.stats import wilson

# (input, output) USD per million tokens. Indicative list from the user (2026-11); replace with measured cost as it accrues.
INDICATIVE_USD_PER_MTOK = {
    "claude-haiku-5-5": (0.1, 0.5), "gpt-5.6-luna": (0.2, 1.2), "gemini-3.8-flash": (0.75, 3.75),
    "claude-sonnet-5-5": (2.0, 10.0), "gemini-4-argon": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0),
    "gpt-6-astra": (10.0, 50.0),
}


def per_model(entries: list) -> dict:
    """Aggregate ledger entries into per-model measured totals."""
    agg = defaultdict(lambda: {"episodes": 0, "success": 0, "prompt_tokens": 0, "completion_tokens": 0,
                               "episodes_cost_known": 0, "cost_usd_known": 0.0})
    quarantined = accepted = 0
    for e in entries:
        quarantined += int(e.get("quarantined", 0))
        accepted += int(e.get("accepted", 0))
        for name, m in e.get("models", {}).items():
            a = agg[name]
            a["episodes"] += m["episodes"]
            a["success"] += m["success"]
            a["prompt_tokens"] += m.get("prompt_tokens", 0)
            a["completion_tokens"] += m.get("completion_tokens", 0)
            if m.get("cost_usd") is not None:
                a["episodes_cost_known"] += m["episodes"]
                a["cost_usd_known"] += m["cost_usd"]
    out = {}
    for name, a in agg.items():
        n = a["episodes"]
        if a["episodes_cost_known"]:
            cpe, src = a["cost_usd_known"] / a["episodes_cost_known"], "measured_cost"
        elif n and name in INDICATIVE_USD_PER_MTOK:
            pin, pout = INDICATIVE_USD_PER_MTOK[name]
            cpe = (a["prompt_tokens"] * pin + a["completion_tokens"] * pout) / 1e6 / n
            src = "tokens_x_indicative"
        else:
            cpe, src = None, "no_data"
        lo, hi = wilson(a["success"], n) if n else (0.0, 1.0)
        out[name] = {**a, "cost_per_episode_usd": cpe, "cost_source": src,
                     "success_rate": a["success"] / n if n else None, "success_wilson95": [lo, hi],
                     "tokens_per_episode": ((a["prompt_tokens"] + a["completion_tokens"]) / n) if n else None}
    out["_ledger"] = {"accepted": accepted, "quarantined": quarantined,
                      "quarantine_share": quarantined / (accepted + quarantined) if accepted + quarantined else None}
    return out


def cost_per_success(m: dict) -> dict:
    """USD per verified success with a Wilson range on the success rate (None if undefined)."""
    c = m.get("cost_per_episode_usd")
    if c is None or not m.get("episodes"):
        return {"point": None, "low": None, "high": None}
    p = m["success_rate"]
    lo, hi = m["success_wilson95"]
    return {"point": c / p if p else None, "low": c / hi if hi else None, "high": c / lo if lo else None}


def episodes_for_successes(m: dict, target: int) -> dict:
    """Episodes needed for ``target`` verified successes at the measured rate (point and Wilson-pessimistic)."""
    p = m.get("success_rate")
    lo = m.get("success_wilson95", [0.0, 1.0])[0]
    return {"point": math.ceil(target / p) if p else None, "pessimistic": math.ceil(target / lo) if lo else None}


def project(per: dict, plan: dict) -> dict:
    """Cost of running ``plan`` = {model: episodes}. Totals only sum priced models; ``complete`` says if all were."""
    rows, total, complete = {}, 0.0, True
    for name, n in plan.items():
        m = per.get(name)
        c = None if m is None else m["cost_per_episode_usd"]
        if c is None:
            rows[name] = {"episodes": n, "usd": None, "source": "no_data"}
            complete = False
        else:
            rows[name] = {"episodes": n, "usd": round(c * n, 4), "source": m["cost_source"]}
            total += c * n
    return {"rows": rows, "total_usd_priced_only": round(total, 4), "complete": complete}
