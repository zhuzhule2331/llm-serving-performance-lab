#!/usr/bin/env python3
"""CPU-only preflight for the historical TP2 W8 overlay.

This tool is new public code. It does not import torch, vLLM or Triton and it does
not allocate GPU memory. A successful check means only that the public dependency
files and environment variables are internally consistent; it is not a GPU test.

The historical overlay has two real dependencies in the companion single-GPU
project:

    qwen3vl-single-gpu-inference/quantization/exp015_dual_path.py
    qwen3vl-single-gpu-inference/quantization/exp017_w8a8_prefill.py

The overlay's ``sitecustomize.py`` exits the Python process with status 78 when
either overlay hash does not match its environment variable. Never install that
hook globally or add the overlay to a global ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

PLUGIN_SHA256 = "8efa2e59c52bc681456a730da27b732da4a35644ed6f6ba65a6390cfe6359727"
KERNEL_SHA256 = "377bccad52bc6058cf8fbbc8e4f7bd256931f50e53705cedaedbaf31eedfdab8"
EXP015_SHA256 = "779c504cc659fb92add667e471a3decbc2d99dd24a49ac7dc6e0e472204d5a7e"
EXP017_SHA256 = "322367726b4d0459d38a0f97bb4591b0b3b7e9a006ff88b233a74e2de508b770"

REQUIRED_ENV = {
    "MLP_W8_PILOT": "1",
    "MLP_W8_LAYER_IDS": "all",
    "MLP_W8_SINGLE_RESIDENT": "1",
    "MLP_W8_PATH_POLICY": "BOTH",
    "E5L_EXPECTED_VARIANT": "DYNAMIC",
    "E5K_EXPECTED_VARIANT": "DYNAMIC",
    "E5L_ENFORCE": "1",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def check(repo_root: Path | None = None, environ: dict[str, str] | None = None) -> dict:
    """Return a structured preflight report without importing GPU libraries."""
    root = (repo_root or default_repo_root()).resolve()
    env = dict(os.environ if environ is None else environ)
    errors: list[str] = []
    warnings: list[str] = []

    overlay = root / "multi_gpu/tensor_parallel/overlay"
    plugin = overlay / "mlp_w8_pilot/__init__.py"
    kernel = overlay / "mlp_w8_pilot/e5j_generated_kernels.py"
    single_gpu = root / "qwen3vl-single-gpu-inference/quantization"
    exp015 = single_gpu / "exp015_dual_path.py"
    exp017 = single_gpu / "exp017_w8a8_prefill.py"

    files = {
        "plugin": (plugin, PLUGIN_SHA256),
        "kernel": (kernel, KERNEL_SHA256),
        "exp015_dual_path": (exp015, EXP015_SHA256),
        "exp017_w8a8_prefill": (exp017, EXP017_SHA256),
    }
    hashes = {}
    for label, (path, expected) in files.items():
        if not path.is_file():
            errors.append(f"missing dependency: {path}")
            hashes[label] = None
            continue
        actual = sha256_file(path)
        hashes[label] = actual
        if actual != expected:
            errors.append(f"hash mismatch for {label}: {actual} != {expected}")

    for key, value in REQUIRED_ENV.items():
        if env.get(key) != value:
            errors.append(f"environment {key} must be {value!r}, got {env.get(key)!r}")

    e5l_root = Path(env.get("E5L_ROOT", "")).expanduser()
    if not env.get("E5L_ROOT"):
        errors.append("E5L_ROOT is not set")
    elif not (e5l_root / "exp015_dual_path.py").is_file() or not (e5l_root / "exp017_w8a8_prefill.py").is_file():
        errors.append("E5L_ROOT does not contain the two quantization modules")

    plugin_file = Path(env.get("E5L_PLUGIN_FILE", "")).expanduser()
    if not env.get("E5L_PLUGIN_FILE"):
        errors.append("E5L_PLUGIN_FILE is not set")
    elif plugin_file.resolve() != plugin.resolve():
        errors.append("E5L_PLUGIN_FILE must point at the public overlay plugin")
    if env.get("E5L_EXPECTED_SHA256") != PLUGIN_SHA256:
        errors.append("E5L_EXPECTED_SHA256 does not match the public plugin")
    if env.get("MG04_TP_W8_KERNEL_SHA256") != KERNEL_SHA256:
        errors.append("MG04_TP_W8_KERNEL_SHA256 does not match the public kernel")

    pythonpath = [Path(p).expanduser().resolve() for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if overlay.resolve() not in pythonpath:
        errors.append("PYTHONPATH must include the public overlay directory")
    if not env.get("PYTHONPATH"):
        warnings.append("PYTHONPATH is empty; the historical launch used the overlay and the E5L root")

    return {
        "status": "PASS" if not errors else "FAIL",
        "scope": "CPU_ONLY_CONFIGURATION_PREFLIGHT_NOT_A_GPU_TEST",
        "repo_root": str(root),
        "overlay": str(overlay),
        "hashes": hashes,
        "errors": errors,
        "warnings": warnings,
        "semantics": "HISTORICAL_OVERLAY_NOT_A_PORTABLE_PRODUCTION_SERVER",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    report = check(args.repo_root)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"status: {report['status']}")
        for error in report["errors"]:
            print(f"ERROR: {error}")
        for warning in report["warnings"]:
            print(f"WARN: {warning}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
