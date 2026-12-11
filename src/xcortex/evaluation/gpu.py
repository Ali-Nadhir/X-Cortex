"""Per-case CUDA allocator peaks and synchronized wall time, not VRAM estimates."""
from __future__ import annotations

import time
from typing import Any


class GPUCaseMonitor:
    def __init__(self, device: str, *, enabled: bool = True):
        self.requested = device
        self.enabled = enabled
        self.torch: Any = None
        self.device: Any = None
        self.started: float | None = None

    def start(self):
        if not self.enabled or not (self.requested == "auto" or self.requested.startswith("cuda")):
            return
        import torch
        if not torch.cuda.is_available():
            if self.requested.startswith("cuda"):
                raise RuntimeError("CUDA requested but unavailable; experiment will not fall back to CPU")
            return
        self.torch = torch
        self.device = torch.device("cuda" if self.requested == "auto" else self.requested)
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        self.started = time.perf_counter()

    def finish(self) -> dict:
        if self.torch is None or self.started is None:
            return {"measured": False, "requested_device": self.requested}
        torch = self.torch
        torch.cuda.synchronize(self.device)
        return {"measured": True, "device": str(self.device), "gpu_name": torch.cuda.get_device_name(self.device),
                "torch_version": torch.__version__, "cuda_runtime_version": torch.version.cuda,
                "synchronized_case_seconds": time.perf_counter() - self.started,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
                "scope": "this process CUDA allocator during case, includes collectors and reasoner; not total board usage"}
