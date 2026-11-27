"""Build and inspect local CUDA shared libraries. No CUDA contexts are created here."""
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from .abi import ABI, TARGETS, filename, source_filename
from .config import SOURCE


def command(config, name, output):
    args = [config.nvcc, "-std=c++17", "-O3", "-arch=sm_86", "-Xcompiler=-fPIC", "-shared"]
    if name == "cutlass_int8" and config.cutlass:
        args += ["-I", str(config.cutlass)]
    return [*args, str(SOURCE / "cuda" / source_filename(name)), "-o", str(output)]


def check_symbols(path, name):
    listing = subprocess.check_output(["nm", "-D", "--defined-only", str(path)], text=True)
    symbols = {line.split()[-1] for line in listing.splitlines() if line.split()}
    missing = ABI[name].keys() - symbols
    if missing:
        raise RuntimeError(f"{path.name} is missing ABI symbols: {', '.join(sorted(missing))}")


def build(config, target, dry_run=False):
    names = TARGETS[target]
    if not names:
        print("B2: Triton JIT at runtime; no native libraries to build")
        return
    if dry_run:
        for name in names:
            print(shlex.join(command(config, name, config.library / filename(name))))
        if "cutlass_int8" in names and config.cutlass is None:
            print("MISSING: set environment.cutlass_include before building CUTLASS")
        return
    if "cutlass_int8" in names:
        if config.cutlass is None or not (config.cutlass / "cutlass/cutlass.h").is_file():
            raise ValueError("Set environment.cutlass_include to the pinned CUTLASS include directory")
    config.library.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=config.library) as staging:
        # Publish artifacts after every requested compilation and ABI check succeeds.
        for name in names:
            path = Path(staging) / filename(name)
            subprocess.run(command(config, name, path), check=True)
            check_symbols(path, name)
        for name in names:
            path = Path(staging) / filename(name)
            output = config.library / path.name
            os.replace(path, output)
            digest = hashlib.sha256(output.read_bytes()).hexdigest()
            print(f"PASS host symbols {output.name} sha256={digest}")
