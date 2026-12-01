"""Attach split / class-balance diagnostics to an exported model bundle.

    PYTHONPATH=src python -m housing_tft.split_report
    PYTHONPATH=src python -m housing_tft.split_report --bundle web/model --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from housing_tft.data import (
    HEADLINE_ORIGIN,
    Split,
    assign_splits,
    build_split_diagnostics,
    build_windows,
    fit_scaler,
    group_rows,
    load_panel,
)

ROOT = Path(__file__).resolve().parents[2]


def enrich_bundle(bundle: Path, seed: int, panel: Path | None) -> dict:
    metrics_path = bundle / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(metrics_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    split_path = bundle / "split.json"
    default_panel = ROOT / "data" / "panel_100.xlsx"
    if not default_panel.exists():
        default_panel = ROOT / "data" / "panel.xlsx"
    rows = load_panel(panel or default_panel)
    grouped = group_rows(rows)
    if split_path.exists():
        split_doc = json.loads(split_path.read_text(encoding="utf-8"))
        split = Split(fit=split_doc["fit"], val=split_doc["val"], test=split_doc["test"])
    else:
        split = assign_splits(list(grouped), seed=seed)
    scaler = fit_scaler(grouped, split.fit)
    fit_w, _ = build_windows(grouped, split.fit, scaler)
    origin = int(metrics.get("headline_origin", {}).get("time_idx", HEADLINE_ORIGIN))
    diagnostics = build_split_diagnostics(
        grouped,
        split,
        origin,
        fit_y_fut=fit_w["y_fut"],
        class_counts_fit_windows=metrics.get("class_counts_fit_windows"),
    )
    diagnostics["seed"] = seed
    diagnostics["inner_seed"] = metrics.get("inner_seed", seed + 1)
    metrics["split_diagnostics"] = diagnostics
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description="Write split_diagnostics into metrics.json")
    parser.add_argument("--bundle", type=Path, default=ROOT / "web" / "model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--panel", type=Path, default=None)
    args = parser.parse_args()
    diag = enrich_bundle(args.bundle.resolve(), args.seed, args.panel)
    fam = diag["families"]
    print(
        f"Updated {args.bundle / 'metrics.json'}: "
        f"{fam['fit']} fit / {fam['validation']} val / {fam['test']} test · "
        f"origin balance max Δ {diag['at_origin']['max_abs_pp_vs_test']:.2f} pp"
    )


if __name__ == "__main__":
    main()