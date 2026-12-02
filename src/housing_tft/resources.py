"""Measure training / bundle / inference footprint for reporting (not live telemetry).

Energy numbers use a documented wattage prior — not metered at the wall socket.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from housing_tft.data import INPUT_KEYS
from housing_tft.forecast import predict_batch

ROOT = Path(__file__).resolve().parents[2]

# Rough average system draw during the phase (watts). See compute_footprint["energy_note"].
_DEFAULT_WATTS = {"cpu": 35.0, "mps": 28.0, "cuda": 95.0}


def peak_rss_mb() -> float | None:
    try:
        raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (ValueError, OSError):
        return None
    if platform.system() == "Darwin":
        return round(raw / (1024 * 1024), 1)
    return round(raw / 1024, 1)


def torch_runtime() -> dict:
    info: dict = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "threads": int(torch.get_num_threads()),
    }
    if torch.cuda.is_available():
        info["device"] = "cuda"
        info["device_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_total_memory_gb"] = round(getattr(props, "total_memory", 0) / (1024**3), 2)
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        info["device"] = "mps"
        info["device_name"] = "Apple Metal (MPS)"
    else:
        info["device"] = "cpu"
        info["device_name"] = platform.processor() or "CPU"
    return info


def count_weight_bytes(state_dict: dict) -> int:
    total = 0
    for tensor in state_dict.values():
        if isinstance(tensor, torch.Tensor):
            total += tensor.numel() * tensor.element_size()
    return total


def bundle_sizes(bundle: Path) -> dict[str, int]:
    names = ("model.json", "metrics.json", "cohort.json", "examples.json", "histories.json", "split.json", "parity.json")
    sizes = {}
    for name in names:
        path = bundle / name
        if path.is_file():
            sizes[name] = path.stat().st_size
    if sizes:
        sizes["total_json_bytes"] = sum(sizes.values())
    pt = ROOT / "artifacts" / "tft.pt"
    if pt.is_file():
        sizes["artifacts_tft_pt_bytes"] = pt.stat().st_size
    return sizes


def benchmark_pytorch_forward(model: torch.nn.Module, arrays: dict, *, batch_size: int = 8, warmup: int = 5, repeats: int = 40) -> dict:
    model.eval()
    n = min(len(arrays["y_now"]), batch_size)
    sel = np.arange(n)
    batch = [torch.from_numpy(arrays[key][sel]) for key in INPUT_KEYS]
    device = next(model.parameters()).device
    batch = [t.to(device) for t in batch]
    with torch.no_grad():
        for _ in range(warmup):
            model(*batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            model(*batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - t0
    ms_batch = (elapsed / repeats) * 1000.0
    return {
        "batch_size": int(n),
        "repeats": repeats,
        "ms_per_batch": round(ms_batch, 3),
        "ms_per_whanau": round(ms_batch / max(n, 1), 3),
        "device": str(device),
    }


def estimate_energy_wh(wall_seconds: float, device: str, *, watts: float | None = None) -> dict:
    draw = watts if watts is not None else _DEFAULT_WATTS.get(device, _DEFAULT_WATTS["cpu"])
    wh = wall_seconds * draw / 3600.0
    return {
        "assumed_avg_watts": draw,
        "estimated_wh": round(wh, 3),
        "estimated_kwh": round(wh / 1000.0, 5),
    }


def build_compute_footprint(
    *,
    parameters: int,
    wall_seconds: float,
    training: dict,
    bundle_dir: Path,
    model: torch.nn.Module | None = None,
    sample_arrays: dict | None = None,
    weight_bytes: int | None = None,
) -> dict:
    runtime = torch_runtime()
    device = runtime["device"]
    rss = peak_rss_mb()
    footprint: dict = {
        "runtime": runtime,
        "training": {
            **training,
            "wall_seconds": wall_seconds,
            "peak_rss_mb": rss,
            "parameters": parameters,
            "weight_mib": round((weight_bytes or 0) / (1024 * 1024), 2),
        },
        "energy_note": (
            "Estimated training energy uses a fixed average power draw for the device class "
            "(CPU ≈35 W, MPS ≈28 W, CUDA ≈95 W), not hardware power meters or CodeCarbon."
        ),
        "energy_training_estimate": estimate_energy_wh(wall_seconds, device),
        "bundle_bytes": bundle_sizes(bundle_dir),
    }
    if model is not None and sample_arrays is not None:
        footprint["inference_pytorch"] = benchmark_pytorch_forward(model, sample_arrays)
    portal = benchmark_portal_js(bundle_dir)
    if portal:
        footprint["inference_portal_js"] = portal
    return footprint


def benchmark_portal_js(bundle_dir: Path) -> dict | None:
    script = ROOT / "scripts" / "benchmark_portal.mjs"
    if not script.is_file():
        return None
    try:
        proc = subprocess.run(
            ["node", str(script), str(bundle_dir / "model.json")],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return {"error": (proc.stderr or proc.stdout or "benchmark failed")[:500]}
    try:
        return json.loads(proc.stdout.strip())
    except json.JSONDecodeError:
        return {"error": "invalid benchmark output"}


def _sample_batch_for_benchmark(metrics: dict) -> tuple[torch.nn.Module, dict, int] | tuple[None, None, None]:
    ckpt = ROOT / "artifacts" / "tft.pt"
    if not ckpt.is_file():
        return None, None, None
    from housing_tft.data import assign_splits, build_windows, fit_scaler, group_rows, load_panel, resolve_headline_origin
    from housing_tft.model import TemporalFusionTransformer

    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = TemporalFusionTransformer(**config)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    weight_bytes = count_weight_bytes(payload["state_dict"])
    cfg = metrics.get("split_config") or {}
    panel = ROOT / cfg.get("panel", "data/panel_100.xlsx")
    if not panel.is_file():
        panel = ROOT / "data" / "panel_100.xlsx"
    if not panel.is_file():
        return model, None, weight_bytes
    seed = int(metrics.get("seed", 42))
    n_train = int(cfg.get("n_train", 80))
    n_val = int(cfg.get("n_val", max(1, round(n_train * 0.2))))
    rows = load_panel(panel)
    grouped = group_rows(rows)
    split = assign_splits(list(grouped), seed=seed, n_train=n_train, n_val=n_val)
    scaler = fit_scaler(grouped, split.fit)
    origin = int(metrics.get("headline_origin", {}).get("time_idx", resolve_headline_origin(grouped)))
    sample, _ = build_windows(grouped, split.test, scaler, origins=[origin])
    return model, sample, weight_bytes


def enrich_metrics_file(bundle: Path, *, bench: bool = True) -> dict:
    metrics_path = bundle / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    model, sample, weight_bytes = (None, None, None)
    if bench:
        model, sample, weight_bytes = _sample_batch_for_benchmark(metrics)
    families = metrics.get("families") or metrics.get("split_diagnostics", {}).get("families") or {}
    training = {
        "epochs_ran": metrics.get("epochs_ran"),
        "best_val_macro_f1_h6": metrics.get("best_val_macro_f1_h6"),
        "batch_size": 128,
        "fit_whanau": families.get("fit"),
        "val_whanau": families.get("validation"),
        "test_whanau": families.get("test"),
    }
    footprint = build_compute_footprint(
        parameters=int(metrics.get("parameters", 0)),
        wall_seconds=float(metrics.get("seconds", 0)),
        training=training,
        bundle_dir=bundle,
        model=model if sample is not None else None,
        sample_arrays=sample,
        weight_bytes=weight_bytes,
    )
    metrics["compute_footprint"] = footprint
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return footprint


def main() -> None:
    parser = argparse.ArgumentParser(description="Attach compute_footprint to metrics.json")
    parser.add_argument("--bundle", type=Path, default=ROOT / "web" / "model")
    parser.add_argument("--no-bench", action="store_true")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    if not (bundle / "metrics.json").is_file():
        raise SystemExit(f"missing {bundle / 'metrics.json'}")
    footprint = enrich_metrics_file(bundle, bench=not args.no_bench)
    e = footprint["energy_training_estimate"]
    b = footprint["bundle_bytes"]
    print(
        f"Updated {bundle / 'metrics.json'}: "
        f"{footprint['runtime']['device']} · "
        f"{footprint['training']['wall_seconds']}s train · "
        f"~{e['estimated_wh']} Wh · "
        f"bundle {b.get('total_json_bytes', 0) / 1e6:.2f} MB JSON",
        flush=True,
    )


if __name__ == "__main__":
    main()