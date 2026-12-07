"""Config loading. Relative paths in configs are relative to the repo root."""
from __future__ import annotations

import os

import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def repo_path(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


def get_device():
    """CUDA if available, else Apple-silicon MPS, else CPU."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device) -> str:
    import platform
    import subprocess
    import torch
    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    if device.type == "mps":
        try:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip()
        except OSError:
            chip = platform.processor()
        return f"{chip} (MPS)"
    return "cpu"


def sync(device):
    """Wait for queued GPU work (for timing)."""
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
