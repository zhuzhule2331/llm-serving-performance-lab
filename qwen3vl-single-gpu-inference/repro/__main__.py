"""CPU-safe CLI for dry-run plans, native builds, synthetic GPU tests and local serving."""
import argparse
import os
import subprocess
import sys

from .abi import BACKENDS, TARGETS
from .build import build
from .config import SOURCE, read_settings
from .service import doctor, probe, serve, verify_worker


def positive(value):
    number = int(value)
    if not 1 <= number <= 2048:
        raise argparse.ArgumentTypeError("Expected an integer in 1..2048")
    return number


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--config", default=os.getenv("QWEN3VL_REPRO_CONFIG", str(SOURCE/"config.example.toml")))
    commands = root.add_subparsers(dest="action", required=True)

    def backend(child):
        child.add_argument("--backend", choices=tuple(BACKENDS), default="b2")

    backend(commands.add_parser("doctor", help="check dependencies without GPU imports"))
    b = commands.add_parser("build", help="compile shared libraries and check exported symbols")
    b.add_argument("--target", choices=tuple(TARGETS), required=True)
    b.add_argument("--dry-run", action="store_true")
    s = commands.add_parser("serve", help="run a loopback-only vLLM server")
    backend(s)
    s.add_argument("--mode", choices=("eager","graph"), default="eager")
    s.add_argument("--dry-run", action="store_true")
    p = commands.add_parser("probe", help="send one short text prompt to the local server")
    p.add_argument("--prompt", default="What is two plus two? Reply briefly.")
    v = commands.add_parser("verify-worker", help="verify registered EngineCore and projection coverage")
    backend(v)
    v.add_argument("--log", required=True)
    v.add_argument("--require-graph", action="store_true")
    c = commands.add_parser("correctness", help="GPU tests using synthetic tensors, no checkpoint")
    backend(c)
    c.add_argument("--m", type=positive, nargs="+", default=(1,4))
    c.add_argument("--graph", action="store_true")
    m = commands.add_parser("bench", help="single synthetic MLP CUDA-event benchmark")
    backend(m)
    m.add_argument("--m", type=positive, default=4)
    m.add_argument("--samples", type=positive, default=20)
    m.add_argument("--mode", choices=("eager","graph"), default="graph")
    m.add_argument("--pace-ms", type=positive)
    compare = m.add_mutually_exclusive_group()
    compare.add_argument("--baseline-bf16", action="store_true")
    compare.add_argument("--method", choices=("A8_SL",))
    return root


def main():
    args = parser().parse_args()
    try:
        config = read_settings(args.config)
        if args.action == "doctor":
            return 0 if doctor(config, args.backend) else 2
        if args.action == "build":
            build(config, args.target, args.dry_run)
        elif args.action == "serve":
            serve(config, args.backend, args.mode, args.dry_run)
        elif args.action == "probe":
            probe(config, args.prompt)
        elif args.action == "verify-worker":
            verify_worker(config, args.backend, args.log, args.require_graph)
        elif args.action in ("correctness", "bench"):
            from .mlp import benchmark, correctness
            if args.action == "correctness":
                correctness(config, args.backend, args.m, args.graph)
            else:
                benchmark(config, args.backend, args.m, args.samples, args.mode,
                          args.pace_ms, args.method, args.baseline_bf16)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
