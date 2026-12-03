"""Low-latency unified policy inference runtime (ONNX Runtime / PyTorch / PD fallback)."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Dict, Optional

import numpy as np


class PolicyRuntime:
    """Unified runtime for 50 Hz locomotion policy deployment with latency profiling."""

    def __init__(self, model_path: Optional[str] = None, backend: str = "auto") -> None:
        self.model_path = str(model_path) if model_path is not None else None
        self.backend = backend
        self._ort_session = None
        self._ort_input_name = None
        self._torch_model = None

        if self.model_path is None or backend == "pd_fallback":
            self.backend = "pd_fallback"
            return

        path = Path(self.model_path)
        if not path.exists():
            raise FileNotFoundError(f"Policy checkpoint not found: {path}")

        if backend in ("auto", "onnx") and path.suffix == ".onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort_session = ort.InferenceSession(
                str(path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._ort_input_name = self._ort_session.get_inputs()[0].name
            self.backend = "onnx"
        elif backend in ("auto", "torch") and path.suffix in (".pt", ".pth"):
            import torch

            self._torch_model = torch.jit.load(str(path), map_location="cpu")
            self._torch_model.eval()
            self.backend = "torch"
        else:
            raise ValueError(f"Unsupported backend={backend} for path={path}")

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Return 8-dim normalized action in [-1, 1] for a single observation."""
        if self.backend == "pd_fallback":
            return np.zeros(8, dtype=np.float32)

        obs_arr = np.asarray(obs, dtype=np.float32)
        if obs_arr.ndim == 1:
            obs_arr = obs_arr[None, :]

        if self.backend == "onnx":
            out = self._ort_session.run(None, {self._ort_input_name: obs_arr})[0]
            return np.clip(out[0].astype(np.float32), -1.0, 1.0)

        if self.backend == "torch":
            import torch

            with torch.no_grad():
                out = self._torch_model(torch.from_numpy(obs_arr)).cpu().numpy()
            return np.clip(out[0].astype(np.float32), -1.0, 1.0)

        raise RuntimeError(f"Invalid backend: {self.backend}")

    def benchmark_latency(self, obs_dim: int = 34, iters: int = 1000, warmup: int = 50) -> Dict[str, float]:
        """Measure single-step inference latency (ms) and effective max control rate (Hz)."""
        rng = np.random.default_rng(0)
        dummy = rng.standard_normal(obs_dim).astype(np.float32)
        for _ in range(warmup):
            _ = self.act(dummy)

        lat_ms = np.empty(iters, dtype=np.float64)
        for i in range(iters):
            t0 = time.perf_counter()
            _ = self.act(dummy)
            lat_ms[i] = (time.perf_counter() - t0) * 1000.0

        p50 = float(np.percentile(lat_ms, 50))
        p95 = float(np.percentile(lat_ms, 95))
        p99 = float(np.percentile(lat_ms, 99))
        mean = float(np.mean(lat_ms))
        return {
            "backend": self.backend,
            "iters": int(iters),
            "mean_ms": round(mean, 4),
            "p50_ms": round(p50, 4),
            "p95_ms": round(p95, 4),
            "p99_ms": round(p99, 4),
            "max_control_hz": round(1000.0 / max(mean, 1e-6), 1),
            "meets_50hz_budget_2ms": bool(p99 < 2.0),
        }
