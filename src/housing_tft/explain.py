"""Case-level explainability: domain rollups, VSN matrices, and bounded counterfactuals."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

import numpy as np

from housing_tft.data import encode_case, parse_payload
from housing_tft.spec import TIERS, feature_map


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)

COUNTERFACTUAL_SCENARIOS: tuple[dict, ...] = (
    {
        "id": "support_plus_one",
        "label": "One more planned support place",
        "note": "Raises planned support places from the last month; the known-future calendar keeps that level.",
    },
    {
        "id": "burden_down_15pct",
        "label": "Housing cost burden −15%",
        "note": "Scales housing_cost_burden on the latest month down by 15%, floored at zero.",
    },
    {
        "id": "income_up_10pct",
        "label": "Weekly income +10%",
        "note": "Raises weekly_income on the latest month by 10%.",
    },
    {
        "id": "clear_arrears",
        "label": "Clear rent arrears",
        "note": "Sets rent_arrears to zero on every month in the uploaded history.",
    },
    {
        "id": "lease_plus_six",
        "label": "Lease six months longer",
        "note": "Adds six months to lease_months_remaining on the latest month when it is not open-ended (99).",
    },
)


def _feature_meta(name: str, weight: float) -> dict:
    feature = feature_map()[name]
    return {
        "name": feature.name,
        "domain": feature.domain,
        "role": feature.role,
        "sensitive": feature.sensitive,
        "description": feature.description,
        "weight": float(weight),
    }


def domain_rollup(names: list[str], weights: np.ndarray) -> list[dict]:
    spec = feature_map()
    totals: dict[str, float] = defaultdict(float)
    matrix = np.asarray(weights, dtype=np.float64)
    values = matrix if matrix.ndim == 1 else matrix.mean(axis=0)
    for index, name in enumerate(names):
        totals[spec[name].domain] += float(values[index])
    denom = sum(totals.values()) or 1.0
    rows = [{"domain": domain, "share": float(total / denom)} for domain, total in totals.items()]
    rows.sort(key=lambda row: -row["share"])
    return rows


def selection_bundle(
    hist_names: list[str],
    static_names: list[str],
    future_names: list[str],
    w_hist: np.ndarray,
    w_static: np.ndarray,
    w_future: np.ndarray,
    history_labels: list[str],
    future_labels: list[str],
    top_n: int = 10,
) -> dict:
    """Full variable-selection tensors plus summaries for the portal."""
    w_hist = np.asarray(w_hist, dtype=np.float64)
    w_future = np.asarray(w_future, dtype=np.float64)
    w_static = np.asarray(w_static, dtype=np.float64)
    hist_mean = w_hist.mean(axis=0)

    def top(names: list[str], values: np.ndarray, limit: int) -> list[dict]:
        order = np.argsort(-values)[:limit]
        return [_feature_meta(names[int(i)], values[int(i)]) for i in order]

    return {
        "history": {
            "month_labels": list(history_labels),
            "feature_names": list(hist_names),
            "weights": w_hist.tolist(),
            "top_features": top(hist_names, hist_mean, top_n),
            "domains": domain_rollup(hist_names, hist_mean),
        },
        "static": {
            "feature_names": list(static_names),
            "weights": w_static.tolist(),
            "top_features": top(static_names, w_static, min(8, len(static_names))),
            "domains": domain_rollup(static_names, w_static),
        },
        "future": {
            "month_labels": list(future_labels),
            "feature_names": list(future_names),
            "weights": w_future.tolist(),
            "at_horizon": {
                "3": top(future_names, w_future[2], min(8, len(future_names))),
                "6": top(future_names, w_future[5], min(8, len(future_names))),
                "12": top(future_names, w_future[11], min(8, len(future_names))),
            },
            "domains": domain_rollup(future_names, w_future.mean(axis=0)),
        },
    }


def attention_by_horizon(attention_row: np.ndarray, history_labels: list[str], future_labels: list[str]) -> dict:
    labels = list(history_labels) + list(future_labels)
    attention_row = np.asarray(attention_row, dtype=np.float64)
    out = {}
    for months, index in ((3, 2), (6, 5), (12, 11)):
        out[str(months)] = {
            "horizon_months": months,
            "labels": labels,
            "weights": [float(v) for v in attention_row[index]],
        }
    return out


def _apply_scenario(history: list[dict], scenario_id: str) -> list[dict]:
    rows = deepcopy(history)
    last = rows[-1]
    if scenario_id == "support_plus_one":
        last["planned_support_places"] = min(20.0, float(last.get("planned_support_places") or 0) + 1.0)
    elif scenario_id == "burden_down_15pct":
        last["housing_cost_burden"] = max(0.0, float(last.get("housing_cost_burden") or 0) * 0.85)
    elif scenario_id == "income_up_10pct":
        last["weekly_income"] = float(last.get("weekly_income") or 0) * 1.1
    elif scenario_id == "clear_arrears":
        for row in rows:
            row["rent_arrears"] = 0.0
    elif scenario_id == "lease_plus_six":
        lease = float(last.get("lease_months_remaining") or 0)
        if lease < 99:
            last["lease_months_remaining"] = lease + 6.0
    else:
        raise ValueError(f"unknown counterfactual scenario: {scenario_id}")
    return rows


def _pack_horizon(probs: np.ndarray) -> dict:
    cls = int(np.argmax(probs))
    tier = TIERS[cls]
    order = np.argsort(-probs)
    return {
        "class_index": cls,
        "tier_id": tier["id"],
        "name": tier["name"],
        "short": tier["short"],
        "probability": float(probs[cls]),
        "margin": float(probs[order[0]] - probs[order[1]]),
        "probabilities": [
            {"tier_id": TIERS[i]["id"], "short": TIERS[i]["short"], "probability": float(probs[i])} for i in range(5)
        ],
    }


def counterfactual_report(model, scaler, payload, calendar=None, horizon_index: int = 5) -> dict:
    """Run bounded what-if scenarios at the six-month decoder step (index 5)."""
    from housing_tft.forecast import predict_batch

    history, future_known = parse_payload(payload)
    arrays, _info = encode_case(history, scaler, future_known, calendar)
    baseline_pred = predict_batch(model, arrays)
    baseline_probs = _softmax(baseline_pred["future"][0, horizon_index])
    baseline = _pack_horizon(baseline_probs)

    scenarios = []
    for spec in COUNTERFACTUAL_SCENARIOS:
        try:
            modified = _apply_scenario(history, spec["id"])
        except ValueError:
            continue
        mod_arrays, _ = encode_case(modified, scaler, future_known, calendar)
        pred = predict_batch(model, mod_arrays)
        probs = _softmax(pred["future"][0, horizon_index])
        packed = _pack_horizon(probs)
        delta = [
            {
                "tier_id": TIERS[i]["id"],
                "short": TIERS[i]["short"],
                "delta": float(probs[i] - baseline_probs[i]),
            }
            for i in range(5)
        ]
        scenarios.append({
            "id": spec["id"],
            "label": spec["label"],
            "note": spec["note"],
            "tier_id": packed["tier_id"],
            "short": packed["short"],
            "probability": packed["probability"],
            "tier_changed": packed["tier_id"] != baseline["tier_id"],
            "delta_top_probability": float(packed["probability"] - baseline["probability"]),
            "delta_probabilities": delta,
        })
    return {
        "horizon_months": horizon_index + 1,
        "baseline": baseline,
        "scenarios": scenarios,
        "disclaimer": (
            "Local what-if on the fitted model only. Scenarios change allowed inputs within plausible bounds; "
            "they are not advice on eligibility or service delivery."
        ),
    }