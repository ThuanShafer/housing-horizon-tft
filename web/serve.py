"""Serve the dashboard and refit the transformer when a seed is chosen.

    python3 serve.py
"""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
sys.path.insert(0, str(ROOT / "src"))

SEED_MIN = 0
SEED_MAX = 100
BUNDLE = WEB / "model" / "seeds"
LOCK = threading.Lock()
BUSY: dict[str, int | None] = {"seed": None}
EXPLORE_META: dict | None = None
INFERENCE: dict | None = None


def ready_seeds() -> list[int]:
    found = [42]
    if BUNDLE.exists():
        for path in BUNDLE.iterdir():
            if path.name.isdigit() and (path / "model.json").exists() and (path / "metrics.json").exists():
                found.append(int(path.name))
    return sorted(set(found))


def explore_meta() -> dict:
    global EXPLORE_META
    if EXPLORE_META is not None:
        return EXPLORE_META
    model_path = WEB / "model" / "model.json"
    metrics_path = WEB / "model" / "metrics.json"
    with model_path.open(encoding="utf-8") as handle:
        model = json.load(handle)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    features = model["features"]
    roles = {role: 0 for role in ("static", "known", "observed", "outcome", "audit", "context")}
    for feature in features:
        roles[feature["role"]] = roles.get(feature["role"], 0) + 1
    EXPLORE_META = {
        "config": model["config"],
        "features": features,
        "hist_names": model["hist_names"],
        "static_names": model["static_names"],
        "future_names": model["future_names"],
        "tiers": model["tiers"],
        "counts": {
            "workbook_fields": len(features),
            "model_tensor_fields": len(model["hist_names"]) + len(model["static_names"]),
            "history_per_month": len(model["hist_names"]),
            "static_inputs": len(model["static_names"]),
            "known_future": len(model["future_names"]),
            "predictors_excluding_outcome": sum(
                1 for feature in features if feature["role"] not in ("audit", "context", "outcome")
            ),
        },
        "metrics": {
            "task": metrics.get("task"),
            "panel": metrics.get("panel"),
            "families": metrics.get("families"),
            "headline_origin": metrics.get("headline_origin"),
            "config": metrics.get("config"),
            "importance": metrics.get("importance"),
        },
        "roles": roles,
    }
    return EXPLORE_META


def inference_bundle():
    """Lazy-load the published PyTorch checkpoint for offline explain APIs."""
    global INFERENCE
    if INFERENCE is not None:
        return INFERENCE
    checkpoint = ROOT / "artifacts" / "tft.pt"
    if not checkpoint.exists():
        raise FileNotFoundError("artifacts/tft.pt is missing. Train with housing_tft.train first.")
    import torch

    from housing_tft.data import Scaler
    from housing_tft.model import TemporalFusionTransformer

    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = TemporalFusionTransformer(**raw["config"])
    model.load_state_dict(raw["state_dict"])
    model.eval()
    INFERENCE = {
        "model": model,
        "scaler": Scaler.from_json(raw["scaler"]),
        "calendar": raw.get("calendar"),
    }
    return INFERENCE


def bundle_ready(seed: int) -> bool:
    if seed == 42 and (WEB / "model" / "model.json").exists():
        return True
    path = BUNDLE / str(seed)
    return (path / "model.json").exists() and (path / "metrics.json").exists()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/seeds":
            self._send({"min": SEED_MIN, "max": SEED_MAX, "ready": ready_seeds(), "busy": BUSY["seed"]})
            return
        if path == "/api/explore":
            self._send(explore_meta())
            return
        if path in ("/explore", "/explore/"):
            self.path = "/tft-explore.html"
            super().do_GET()
            return
        if path in ("/report", "/report/"):
            self.path = "/report.html"
        super().do_GET()

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0"))
        if path == "/api/counterfactual":
            if os.environ.get("VERCEL"):
                self._send(
                    {
                        "error": "Counterfactuals run in the browser. Use the portal forecast view locally for the PyTorch API.",
                    },
                    501,
                )
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send({"error": "Body must be JSON."}, 400)
                return
            try:
                bundle = inference_bundle()
                from housing_tft.explain import counterfactual_report

                self._send(counterfactual_report(bundle["model"], bundle["scaler"], body, bundle.get("calendar")))
            except FileNotFoundError as exc:
                self._send({"error": str(exc)}, 503)
            except Exception as exc:
                self._send({"error": str(exc)}, 500)
            return
        if path != "/api/train":
            self.send_error(404)
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            seed = int(body["seed"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            self._send({"error": "Send a seed integer."}, 400)
            return
        if seed < SEED_MIN or seed > SEED_MAX:
            self._send({"error": f"Choose a seed from {SEED_MIN} to {SEED_MAX}."}, 400)
            return
        if bundle_ready(seed):
            self._send({"ready": True, "seed": seed, "cached": True})
            return
        if os.environ.get("VERCEL"):
            ready = ", ".join(str(item) for item in ready_seeds())
            self._send(
                {
                    "error": (
                        f"Seed {seed} is not published. This site can load {ready}. "
                        "A new seed is fit by running python3 serve.py locally."
                    )
                },
                501,
            )
            return
        if not LOCK.acquire(blocking=False):
            self._send({"error": f"Seed {BUSY['seed']} is still training.", "busy": BUSY["seed"]}, 409)
            return
        BUSY["seed"] = seed
        try:
            out = BUNDLE / str(seed)
            out.mkdir(parents=True, exist_ok=True)
            from housing_tft.train import train_seed

            summary = train_seed(seed, out)
            self._send({"ready": True, "seed": seed, "cached": False, **summary})
        except Exception as exc:
            self._send({"error": str(exc)}, 500)
        finally:
            BUSY["seed"] = None
            LOCK.release()


def main():
    server = ThreadingHTTPServer(("0.0.0.0", 8765), Handler)
    print("Housing Horizon on http://0.0.0.0:8765", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
