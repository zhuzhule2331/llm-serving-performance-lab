"""Offline preflight and loopback-only vLLM service launcher."""
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import sys
import urllib.request

from .abi import BACKENDS, filename
from .build import check_symbols
from .config import GPU_UUID, REPO, validate_model

PLUGIN = "qwen3vl_repro"
GROUP = "vllm.general_plugins"
VALUE = "repro.plugin:register"
DIST = "qwen3vl_repro-0.1.dist-info"
MODULE = "vllm.entrypoints.openai.api_server"


def plugin_metadata(path):
    dist = path / DIST
    dist.mkdir(parents=True, exist_ok=True)
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: qwen3vl-repro\nVersion: 0.1\n")
    (dist / "entry_points.txt").write_text(f"[{GROUP}]\n{PLUGIN} = {VALUE}\n")


def service_command(config, mode):
    args = [
        sys.executable, "-m", MODULE, "--host", "127.0.0.1", "--port", str(config.port),
        "--model", str(config.model), "--served-model-name", config.name, "--dtype", "bfloat16",
        "--tensor-parallel-size", "1", "--pipeline-parallel-size", "1",
        "--max-model-len", str(config.max_len), "--max-num-seqs", str(config.max_seqs),
        "--max-num-batched-tokens", str(config.token_budget),
        "--gpu-memory-utilization", str(config.utilization), "--enable-chunked-prefill",
        "--no-enable-prefix-caching", "--limit-mm-per-prompt", '{"image":1,"video":0}',
    ]
    if mode == "eager":
        return args + ["--enforce-eager"]
    sizes = [value for value in (1, 2, 4, 8) if value <= config.max_seqs]
    compilation = dict(mode=3, cudagraph_mode="FULL_AND_PIECEWISE",
                       cudagraph_capture_sizes=sizes, max_cudagraph_capture_size=max(sizes))
    return args + ["--compilation-config", json.dumps(compilation, separators=(",", ":"))]


def service_environment(config, backend, plugin_path):
    excluded = ("VLLM_", "HYBRID_", "MLP_W8_", "E5L_", "E5K_", "REPRO_")
    env = {k:v for k,v in os.environ.items() if not k.startswith(excluded)}
    cache = config.state / backend
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, (REPO, plugin_path))),
        PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=config.uuid,
        REPRO_BACKEND=backend, REPRO_LIB_DIR=str(config.library), REPRO_LAYERS=json.dumps(config.layers),
        VLLM_PLUGINS=PLUGIN, VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_WSL2_ENABLE_PIN_MEMORY="0", VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS=str(config.omp_threads), TRITON_CACHE_DIR=str(cache / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), VLLM_CACHE_ROOT=str(cache / "vllm"),
    )
    return env


def check_libraries(config, backend, symbols=False):
    missing = [filename(name) for name in BACKENDS[backend] if not (config.library / filename(name)).is_file()]
    if missing:
        raise ValueError(f"Missing native libraries: {', '.join(missing)}")
    if symbols:
        for name in BACKENDS[backend]:
            check_symbols(config.library / filename(name), name)


def doctor(config, backend):
    issues = []
    for name in ("torch", "triton", "vllm"):
        if importlib.util.find_spec(name) is None:
            issues.append(f"Missing Python distribution/module: {name}")
        else:
            try:
                print(f"{name} {metadata.version(name)}")
            except metadata.PackageNotFoundError:
                print(f"{name}: import spec found; distribution metadata unavailable")
    for check in (lambda: validate_model(config.model), lambda: check_libraries(config, backend, symbols=True)):
        try:
            check()
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            issues.append(str(exc))
    if not GPU_UUID.fullmatch(config.uuid):
        issues.append("Set gpu.uuid to a real GPU UUID")
    for issue in issues:
        print(f"BLOCKED {issue}")
    print(f"Offline preflight {'BLOCKED' if issues else 'PASS'}; CUDA and serving NOT_TESTED")
    return not issues


def serve(config, backend, mode, dry_run):
    command = service_command(config, mode)
    if dry_run:
        print(shlex.join(command))
        print(f"backend={backend}, layers={config.layers}, plugin={VALUE}, gpu=gpu.uuid")
        print("Plan only; CUDA and vLLM execution NOT_TESTED")
        return
    if not doctor(config, backend):
        raise ValueError("Preflight failed")
    registration = config.state / "entry_points"
    plugin_metadata(registration)
    env = service_environment(config, backend, registration)
    # Confirm the subprocess can resolve exactly one entry point without importing Torch or vLLM.
    import subprocess
    subprocess.run(
        [sys.executable, "-c",
         f"import importlib.metadata as m; e=list(m.entry_points(group={GROUP!r}, name={PLUGIN!r})); "
         f"assert len(e)==1 and e[0].value=={VALUE!r}; "
         "assert callable(e[0].load())"],
        env=env, cwd=REPO, check=True,
    )
    os.chdir(REPO)
    os.execve(sys.executable, command, env)


def probe(config, prompt):
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    url = f"http://127.0.0.1:{config.port}/v1/chat/completions"
    data = json.dumps(dict(model=config.name, messages=[{"role":"user", "content":prompt}],
                           temperature=0, max_tokens=16)).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type":"application/json"})
    with opener.open(request, timeout=60) as response:
        body = json.load(response)
    content = body["choices"][0]["message"]["content"]
    if not content or body["usage"]["completion_tokens"] <= 0:
        raise RuntimeError("Response does not contain a measured completion")
    print(json.dumps(dict(content=content, usage=body["usage"]), ensure_ascii=False))


def verify_worker(config, backend, log, require_graph=False):
    registered, released, graph_pids = set(), {}, set()
    digest = hashlib.sha256(Path(__file__).with_name("plugin.py").read_bytes()).hexdigest()
    marker = re.compile(r"\[QWEN3VL-REPRO\] pid=(\d+) backend=(b[245]) (.*)")
    engine = re.compile(r"\bEngineCore(?:_[^ )]+)? pid=(\d+)\b")
    with Path(log).open() as stream:
        for line in stream:
            engine_match = engine.search(line)
            if engine_match and re.search(r"Graph capturing finished|Captured.*CUDA graph", line, re.I):
                graph_pids.add(engine_match[1])
            match = marker.search(line)
            if not match or match[2] != backend:
                continue
            pid, message = match[1], match[3]
            if message == f"REGISTERED sha256={digest}":
                registered.add(pid)
            elif message.startswith("RELEASED ") and engine_match and engine_match[1] == pid:
                prefix = message.removeprefix("RELEASED ")
                key = re.search(r"layers\.(\d+)\.mlp\.(gate_up_proj|down_proj)$", prefix)
                if key:
                    released.setdefault(pid, set()).add((int(key[1]),key[2]))
    expected = {(layer, name) for layer in config.layers for name in ("gate_up_proj","down_proj")}
    matching = [pid for pid, rows in released.items() if pid in registered and rows == expected]
    if len(matching) != 1:
        raise ValueError("Expected one EngineCore with matching registration and projection coverage; use a fresh log")
    pid = matching[0]
    if require_graph and pid not in graph_pids:
        raise ValueError("No graph capture marker for the verified EngineCore")
    print(f"PASS EngineCore pid={pid}, {len(expected)} distinct projections")
    print(f"Graph capture marker: {'observed' if pid in graph_pids else 'NOT_OBSERVED'}; replay coverage NOT_TESTED")
