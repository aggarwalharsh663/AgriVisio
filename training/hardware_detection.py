"""Hardware detection and GPU optimization advisor for AgriVisio training."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class HardwareReport:
    gpu_available: bool
    gpu_name: str
    vram_total_mb: int
    vram_free_mb: int
    driver_version: str
    cuda_available: bool
    cuda_framework_reason: str
    cpu_name: str
    cpu_cores: int
    ram_total_gb: float
    ram_available_gb: float
    python_version: str
    frameworks: dict[str, str]
    training_device: str
    selected_framework: str
    recommended_batch_size: int
    recommended_num_workers: int
    mixed_precision_supported: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _detect_nvidia_smi() -> tuple[bool, str, int, int, str]:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return False, "None detected", 0, 0, "N/A"
    try:
        proc = subprocess.run(
            [
                nvsmi,
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return False, "nvidia-smi returned no GPU", 0, 0, "N/A"
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 4:
            return False, first_line, 0, 0, "N/A"
        name = parts[0]
        total_mb = int(float(parts[1]))
        free_mb = int(float(parts[2]))
        driver = parts[3]
        return True, name, total_mb, free_mb, driver
    except Exception:
        return False, "Detection failed", 0, 0, "N/A"


def _detect_memory_gb() -> tuple[float, float]:
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return round(vm.total / (1024 ** 3), 2), round(vm.available / (1024 ** 3), 2)
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return (
                    round(stat.ullTotalPhys / (1024 ** 3), 2),
                    round(stat.ullAvailPhys / (1024 ** 3), 2),
                )
        except Exception:
            pass
    return 0.0, 0.0


def _test_xgboost_cuda(gpu_available: bool) -> tuple[bool, str]:
    if not gpu_available:
        return False, "No NVIDIA GPU detected via nvidia-smi."
    try:
        import numpy as np
        import xgboost as xgb  # type: ignore
    except ImportError:
        return False, "xgboost is not installed in the active Python environment."

    try:
        X = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0]], dtype=np.float32)
        y = np.array([0, 1, 0, 1], dtype=np.int32)
        clf = xgb.XGBClassifier(
            n_estimators=2,
            max_depth=2,
            tree_method="hist",
            device="cuda",
            eval_metric="mlogloss",
        )
        clf.fit(X, y)
        return True, f"XGBoost {xgb.__version__} CUDA hist kernel verified."
    except Exception as exc:
        return False, f"XGBoost CUDA test failed: {exc}"


def _test_torch_cuda() -> tuple[bool, str]:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return True, f"PyTorch {torch.__version__} CUDA {torch.version.cuda} available."
        return False, f"PyTorch {torch.__version__} installed without CUDA support."
    except ImportError:
        return False, "PyTorch not installed (not required for tabular grain pipeline)."


def detect_hardware(prefer_gpu: bool = True, requested_framework: str = "auto") -> HardwareReport:
    gpu_ok, gpu_name, vram_total, vram_free, driver = _detect_nvidia_smi()
    ram_total, ram_avail = _detect_memory_gb()
    cpu_name = platform.processor() or platform.machine() or "Unknown CPU"
    cpu_cores = os.cpu_count() or 1

    frameworks = {
        "scikit-learn": _pkg_version("scikit-learn"),
        "xgboost": _pkg_version("xgboost"),
        "torch": _pkg_version("torch"),
        "opencv-python": _pkg_version("opencv-python"),
        "numpy": _pkg_version("numpy"),
        "scipy": _pkg_version("scipy"),
        "joblib": _pkg_version("joblib"),
    }

    xgb_cuda_ok, xgb_reason = _test_xgboost_cuda(gpu_ok)
    torch_cuda_ok, torch_reason = _test_torch_cuda()

    cuda_available = False
    cuda_reason = xgb_reason
    selected_framework = "sklearn"
    training_device = "CPU"

    req = (requested_framework or "auto").lower()
    if prefer_gpu and req in ("auto", "xgboost"):
        if xgb_cuda_ok:
            cuda_available = True
            training_device = "CUDA"
            selected_framework = "xgboost"
            cuda_reason = xgb_reason
        elif req == "xgboost" and frameworks["xgboost"] != "not-installed":
            selected_framework = "xgboost"
            training_device = "CPU"
            cuda_reason = f"{xgb_reason} Falling back to XGBoost CPU."
        else:
            selected_framework = "sklearn"
            training_device = "CPU"
            if torch_cuda_ok:
                cuda_reason = f"{xgb_reason} ({torch_reason})"
    elif req == "sklearn":
        selected_framework = "sklearn"
        training_device = "CPU"
        cuda_reason = "CPU Scikit-learn explicitly requested in config."
    else:
        selected_framework = "sklearn"
        training_device = "CPU"

    # Recommend batch size / workers based on VRAM & CPU cores
    if cuda_available and vram_total >= 7500:
        batch_size = 256
    elif cuda_available and vram_total >= 3500:
        batch_size = 128
    else:
        batch_size = 64

    num_workers = max(1, min(4, cpu_cores // 2))

    return HardwareReport(
        gpu_available=gpu_ok,
        gpu_name=gpu_name,
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        driver_version=driver,
        cuda_available=cuda_available,
        cuda_framework_reason=cuda_reason,
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        python_version=platform.python_version(),
        frameworks=frameworks,
        training_device=training_device,
        selected_framework=selected_framework,
        recommended_batch_size=batch_size,
        recommended_num_workers=num_workers,
        mixed_precision_supported=cuda_available,
    )


def format_hardware_report(
    report: HardwareReport,
    dataset_summary: str = "Pending validation",
    model_label: str | None = None,
) -> str:
    arch = model_label or (
        "XGBoost Classifier (CUDA Hist)"
        if report.selected_framework == "xgboost" and report.training_device == "CUDA"
        else "XGBoost Classifier (CPU)"
        if report.selected_framework == "xgboost"
        else "Scikit-learn RandomForestClassifier (CPU)"
    )
    vram_str = f"{report.vram_total_mb} MiB ({report.vram_free_mb} MiB free)" if report.gpu_available else "N/A"
    lines = [
        "AGRIVISIO TRAINING INITIALIZATION",
        "----------------------------------",
        f"GPU:             {report.gpu_name}",
        f"Driver:          {report.driver_version}",
        f"CUDA:            {'Available' if report.cuda_available else 'Unavailable'} ({report.cuda_framework_reason})",
        f"VRAM:            {vram_str}",
        f"CPU:             {report.cpu_name} ({report.cpu_cores} logical cores)",
        f"RAM:             {report.ram_total_gb:.2f} GB total ({report.ram_available_gb:.2f} GB available)",
        f"Python:          {report.python_version}",
        f"Frameworks:      sklearn={report.frameworks['scikit-learn']}, xgboost={report.frameworks['xgboost']}, opencv={report.frameworks['opencv-python']}",
        f"Training device: {report.training_device}",
        f"Dataset:         {dataset_summary}",
        f"Model:           {arch}",
    ]
    return "\n".join(lines)


def confirm_cpu_fallback(reason: str, allow_cpu: bool = False, interactive: bool = True) -> bool:
    if allow_cpu:
        return True
    print(f"\n[WARNING] GPU/CUDA acceleration is unavailable: {reason}")
    if not interactive or not sys.stdin.isatty():
        return False
    answer = input("Proceed with CPU training instead? [y/N]: ").strip().lower()
    return answer in ("y", "yes")


if __name__ == "__main__":
    rep = detect_hardware()
    print(format_hardware_report(rep))
    sys.exit(0 if rep.cuda_available else 2)
