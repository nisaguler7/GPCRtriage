"""
utils/hardware.py
Detects the machine (works on any laptop) and recommends ESM-2 size / batch size.

    python -m utils.hardware

The recommendation is a heuristic from VRAM only; the final choice of ESM-2 variant should be
made by grouped CV (train.py --compare-esm), because a bigger language model is not
automatically better on ~250 labelled receptors.
"""
from __future__ import annotations
import os
import platform
import subprocess


def _ram_gb() -> float | None:
    try:
        if platform.system() == "Linux":
            with open("/proc/meminfo") as f:
                return int(f.readline().split()[1]) / 1e6
        import psutil                                       # type: ignore
        return psutil.virtual_memory().total / 1e9
    except Exception:                                       # noqa: BLE001
        return None


def detect() -> dict:
    info = {"cpu": platform.processor() or platform.machine(), "cpu_threads": os.cpu_count(),
            "ram_gb": _ram_gb(), "gpu": None, "vram_gb": None, "cuda": False}
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(gpu=p.name, vram_gb=p.total_memory / 1e9, cuda=True)
    except Exception:                                       # noqa: BLE001
        pass
    if info["gpu"] is None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout.strip().split("\n")[0]
            name, mem = [x.strip() for x in out.split(",")]
            info.update(gpu=name, vram_gb=float(mem) / 1024)
        except Exception:                                   # noqa: BLE001
            pass
    return info


def recommend(info: dict | None = None) -> dict:
    info = info or detect()
    v = info.get("vram_gb") if info.get("cuda") else None
    if v is None:
        rec = dict(esm="esm2_t12_35M_UR50D", batch=2, fp16=False, xgb_device="cpu")
    elif v >= 7.5:
        rec = dict(esm="esm2_t33_650M_UR50D", batch=4, fp16=True, xgb_device="cuda")
    elif v >= 5.5:
        rec = dict(esm="esm2_t30_150M_UR50D", batch=4, fp16=True, xgb_device="cuda")
    elif v >= 3.5:
        rec = dict(esm="esm2_t12_35M_UR50D", batch=4, fp16=True, xgb_device="cuda")
    else:
        rec = dict(esm="esm2_t6_8M_UR50D", batch=2, fp16=False, xgb_device="cpu")
    rec["note"] = ("ESM-2 inference for ~400 sequences takes minutes even on CPU; model size is not a compute "
                   "problem here. Pick the variant with the best grouped-CV score (train.py --compare-esm).")
    return rec


if __name__ == "__main__":
    i = detect()
    print("Detected:", i)
    print("Recommended:", recommend(i))
    print("\nSet before training, e.g. (PowerShell):  $env:AGENTGPCR_ESM='%s'; $env:AGENTGPCR_XGB_DEVICE='%s'"
          % (recommend(i)["esm"], recommend(i)["xgb_device"]))
