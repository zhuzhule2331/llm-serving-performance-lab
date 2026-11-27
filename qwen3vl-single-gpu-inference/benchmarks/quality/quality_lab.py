
import ast
import base64
import concurrent.futures
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(os.environ["PERF_ROOT"])
WORK = Path(os.environ["QUALITY_ROOT"])
PREV = Path(os.environ["VALIDATED_ROOT"])

GPU = os.environ["BENCH_GPU_UUID"]

PORT = 8019
BASE = f"http://127.0.0.1:{PORT}"

QROOT = ROOT / "joint01b_quality_workspace"

HIST = QROOT / "w8_pair_20261124_142814_2699575"

VAL = (
    ROOT
    / "exp087e4b_filtered_val_20261122_143139"
)

LEGACY = (
    ROOT
    / "exp087e5k_runtime_dynamic"
)

BOOTSTRAP = (
    ROOT
    / "exp087e5l_bootstrap"
)

SOURCE = ROOT / "joint01b_quality_bf16_goldfix.py"

MANIFEST_SHA = (
    "1d6f0a58c6a320d535f477ad668627dde"
    "37a6e34cc1d12c1ea14286ac6e043f0"
)

FROZEN_SHA = (
    "d79a0609970c94a35ad89c83ed8b8a10f"
    "8ed8845fa724a2d36975c27b169bb42"
)

SCORER_SHA = (
    "b21a4e6099b436aaa4a28fb72b8253445"
    "d947e3868228579cd9b5f2682ff4b5e"
)

BF16_SHA = (
    "54f7c785896be78c50aa8f8494cf1e618a"
    "59072e8e97a26af6bc561807b165d6"
)

DYNAMIC_SHA = (
    "cd61421c8692a2161e1aa0c89b85f887a"
    "72e95ba0947f20f43cb815a9dfbb0c1"
)

LEGACY_SHA = (
    "686b7e5b94c75658603da5b04d48f019"
    "3f330bb95334c07fb733be46163f004b"
)


def digest(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def read_jsonl(path):

    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def save(path, obj):

    Path(path).write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
        )
    )


def gpu_state():

    state = subprocess.check_output(
        [
            "nvidia-smi",
            "-i", GPU,
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )

    return tuple(
        int(v.strip())
        for v in state.split(",")
    )


def require_idle():

    used, util = gpu_state()

    print(
        f"GPU0: {used} MiB, {util}%",
        flush=True,
    )

    assert used <= 256
    assert util == 0



def require_port_free(timeout=90):

    import errno

    deadline = time.monotonic() + timeout

    next_notice = 0.0

    while True:

        try:

            with socket.socket(
                socket.AF_INET,
                socket.SOCK_STREAM,
            ) as sock:

                sock.setsockopt(
                    socket.SOL_SOCKET,
                    socket.SO_REUSEADDR,
                    1,
                )

                sock.bind(
                    ("127.0.0.1", PORT)
                )

            print(
                f"PORT_AVAILABLE {PORT}",
                flush=True,
            )

            return

        except OSError as exc:

            if exc.errno != errno.EADDRINUSE:

                raise

            now = time.monotonic()

            if now >= deadline:

                print(
                    "PORT_RELEASE_TIMEOUT",
                    PORT,
                    flush=True,
                )

                subprocess.run(
                    ["ss", "-ltnp"],
                    check=False,
                )

                raise RuntimeError(
                    f"Port {PORT} remains occupied. "
                    "No unrelated process was terminated."
                ) from exc

            if now >= next_notice:

                print(
                    f"PORT_BUSY {PORT}; "
                    "waiting for normal TCP release",
                    flush=True,
                )

                next_notice = now + 10

            time.sleep(1)


# ============================================================
# 1. Historical provenance
# ============================================================

print("========== HISTORICAL PROVENANCE ==========")

assert digest(SOURCE) == SCORER_SHA

assert digest(
    VAL / "manifest.json"
) == MANIFEST_SHA

assert digest(
    LEGACY / "mlp_w8_pilot/__init__.py"
) == LEGACY_SHA

old_dynamic_file = (
    HIST / "dynamic/requests.jsonl"
)

assert digest(
    old_dynamic_file
) == DYNAMIC_SHA

assert read_json(
    HIST / "status.json"
)["stage"] == "QUALITY_GATE_PASS"

old_dynamic = read_jsonl(
    old_dynamic_file
)

assert len(old_dynamic) == 68

# Find BF16 by its exact content hash.
# No filename guessing and no new dataset sampling.

bf16_matches = []

for p in QROOT.rglob("*.jsonl"):

    if "joint02_factorial" in p.parts:
        continue

    if p.stat().st_size > 16 * 1024**2:
        continue

    if digest(p) == BF16_SHA:

        bf16_matches.append(p)

assert bf16_matches, (
    "Historical BF16 prediction file not found"
)

old_bf16_file = sorted(
    bf16_matches
)[0]

old_bf16 = read_jsonl(
    old_bf16_file
)

assert len(old_bf16) == 68

print("Historical BF16:", old_bf16_file)
print("Historical Dynamic:", old_dynamic_file)

# Import the original scorer with CUDA hidden.

spec = importlib.util.spec_from_file_location(
    "original_quality_scorer",
    SOURCE,
)

q = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = q

spec.loader.exec_module(q)

assert digest(q.FROZEN) == FROZEN_SHA

assert digest(
    Path(q.VAL) / "manifest.json"
) == MANIFEST_SHA

frozen = read_json(q.FROZEN)

print("Frozen cohort:", q.FROZEN)

print(
    "Original scorer:",
    inspect.signature(q.score),
)

print(inspect.getsource(q.score))

manifest = read_json(
    VAL / "manifest.json"
)

assert len(manifest["cases"]) == 1918

manifest_by_id = {
    c["id"]: c
    for c in manifest["cases"]
}

assert len(manifest_by_id) == 1918

assert [
    r["id"] for r in old_bf16
] == [
    r["id"] for r in old_dynamic
]

assert len({
    r["id"] for r in old_dynamic
}) == 68

for a, b in zip(
    old_bf16, old_dynamic
):

    for field in (
        "id",
        "split",
        "answers",
        "image_sha256",
        "payload_sha256",
    ):

        assert a[field] == b[field], (
            field, a["id"]
        )

print("Historical pairing: PASS")


# ============================================================
# 2. Reuse the exact original request construction.
#
# Extract only the payload and wire expressions.
# Do not execute the original evaluator's server controller.
# ============================================================

print("\n========== REQUEST CONTRACT ==========")

tree = ast.parse(
    SOURCE.read_text()
)

request_node = next(
    n for n in tree.body

    if isinstance(n, ast.FunctionDef)
    and n.name == "request"
)


def assignment_expr(name):

    matches = []

    for node in ast.walk(request_node):

        if isinstance(node, ast.Assign):

            if any(
                isinstance(t, ast.Name)
                and t.id == name

                for t in node.targets
            ):

                matches.append(node.value)

        elif isinstance(node, ast.AnnAssign):

            if (
                isinstance(node.target, ast.Name)
                and node.target.id == name
            ):

                matches.append(node.value)

    assert len(matches) == 1, (
        "Unexpected original assignment",
        name,
        len(matches),
    )

    return compile(
        ast.Expression(matches[0]),
        str(SOURCE),
        "eval",
    )


payload_expr = assignment_expr("payload")
wire_expr = assignment_expr("wire")

historical_launch = read_json(
    HIST / "dynamic/server/launch.json"
)

historical_cmd = historical_launch["cmd"]


def get_arg(cmd, key):

    if key in cmd:

        return cmd[cmd.index(key) + 1]

    matches = [
        v.split("=", 1)[1]
        for v in cmd
        if v.startswith(key + "=")
    ]

    assert len(matches) == 1, key

    return matches[0]


MODEL_NAME = get_arg(
    historical_cmd,
    "--served-model-name",
)

print("Historical model alias:", MODEL_NAME)

REQUESTS = []

for row in old_dynamic:

    c = dict(
        manifest_by_id[row["id"]]
    )

    c["answers"] = row["answers"]

    image_path = (
        VAL / c["image_path"]
    ).resolve()

    assert image_path.is_file()

    assert digest(image_path) == row[
        "image_sha256"
    ]

    assert c["image_sha256"] == row[
        "image_sha256"
    ]

    image = (
        "data:image/png;base64,"
        + base64.b64encode(
            image_path.read_bytes()
        ).decode()
    )

    scope = dict(vars(q))

    scope.update({
        "c": c,
        "image": image,
        "lab": SimpleNamespace(
            NAME=MODEL_NAME
        ),
        "json": json,
    })

    try:

        payload = eval(
            payload_expr,
            scope,
        )

        scope["payload"] = payload

        wire = eval(
            wire_expr,
            scope,
        )

    except Exception:

        print(inspect.getsource(q.request))
        raise

    if isinstance(wire, str):

        wire = wire.encode()

    assert isinstance(wire, bytes)

    actual_sha = hashlib.sha256(
        wire
    ).hexdigest()

    if actual_sha != row["payload_sha256"]:

        print(inspect.getsource(q.request))

        raise AssertionError((
            "PAYLOAD_HASH_MISMATCH",
            row["id"],
            actual_sha,
            row["payload_sha256"],
        ))

    assert payload["temperature"] == 0
    assert payload["max_tokens"] == 64

    assert not payload.get("ignore_eos", False)
    assert not payload.get("stream", False)

    REQUESTS.append({
        "id": row["id"],
        "split": row["split"],
        "answers": row["answers"],
        "image_sha256": row["image_sha256"],
        "payload_sha256": actual_sha,
        "wire": wire,
    })

    print(
        "PAYLOAD_EXACT_PASS",
        row["id"],
        flush=True,
    )

WARMUP = [
    r for r in REQUESTS
    if r["split"] == "warmup"
]

MEASURED = [
    r for r in REQUESTS
    if r["split"] != "warmup"
]

assert len(WARMUP) == 4
assert len(MEASURED) == 64

assert len({
    r["split"] for r in MEASURED
}) == 1

print("Historical payload hashes: 68/68 PASS")


# ============================================================
# 3. Verify the original scoring semantics.
# ============================================================

def score_answer(answer, answers):

    result = q.score(answer, answers)

    assert isinstance(
        result, (tuple, list)
    ), result

    assert len(result) == 2

    exact, relaxed = result

    return bool(exact), bool(relaxed)


for name, rows in (
    ("BF16", old_bf16),
    ("DYNAMIC", old_dynamic),
):

    for r in rows:

        assert not r["error"]

        exact, relaxed = score_answer(
            r["answer"],
            r["answers"],
        )

        assert exact == r["raw_exact"], (
            name, r["id"], "exact"
        )

        assert relaxed == r["raw_relaxed"], (
            name, r["id"], "relaxed"
        )

    measured = [
        r for r in rows
        if r["split"] != "warmup"
    ]

    assert len(measured) == 64

    assert sum(
        r["exact"] for r in measured
    ) == 42

    assert sum(
        r["relaxed"] for r in measured
    ) == 46

    assert not any(
        r["truncated"] for r in measured
    )

    print(
        "HISTORICAL_SCORER_PASS",
        name,
        len(rows),
    )

print("HISTORICAL_CONTRACT_ALL_PASS")

save(
    WORK / "preflight.json",
    {
        "manifest_sha256": MANIFEST_SHA,
        "frozen_sha256": FROZEN_SHA,
        "scorer_sha256": SCORER_SHA,
        "historical_bf16_sha256": BF16_SHA,
        "historical_dynamic_sha256": DYNAMIC_SHA,
        "payload_hash_checks": len(REQUESTS),
        "historical_score_checks": 136,
        "model_alias": MODEL_NAME,
        "cases": [
            {
                k: v
                for k, v in r.items()
                if k != "wire"
            }
            for r in REQUESTS
        ],
    },
)


# ============================================================
# 4. Common server configuration
# ============================================================

validated = read_json(
    PREV / "compiled_model_results.json"
)

assert validated["resident_projections"] == 72

command = read_json(
    PREV / "compiled_server_command.json"
)

assert "--enforce-eager" not in command

assert get_arg(
    command, "--max-num-batched-tokens"
) == "2048"

assert get_arg(
    command, "--max-model-len"
) == "4096"

assert get_arg(
    command, "--max-num-seqs"
) == "8"

assert get_arg(
    command, "--port"
) == str(PORT)

command[
    command.index("--served-model-name") + 1
] = MODEL_NAME

config = json.loads(
    get_arg(command, "--compilation-config")
)

assert config["cudagraph_capture_sizes"] == [
    1, 2, 4, 8
]

assert config["cudagraph_mode"] == (
    "FULL_AND_PIECEWISE"
)

assert command.count("--compilation-config") == 1

# Use the exact same command across all variants.
# Backend selection changes only through environment.

save(
    WORK / "common_command.json",
    command,
)


QUIET_RUNTIME_ROOT = Path('/REPLACE_WITH_LOCAL_HOME/llm/vlm_teaching_lab/perf_lab/kernel01_09c1_dynamic_quiet_ZNSOv0')
QUIET_RUNTIME_SHA = '0579d1784cad8c79534343d07be658a292e74e368749f84491d9edfb92294183'

def make_env(variant, directory):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('MLP_W8_', 'E5K_', 'E5L_', 'HYBRID_', 'VLLM_'))}
    env.update({'CUDA_VISIBLE_DEVICES': GPU, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'VLLM_USE_V2_MODEL_RUNNER': '0', 'VLLM_WSL2_ENABLE_PIN_MEMORY': '0', 'VLLM_WORKER_MULTIPROC_METHOD': 'spawn', 'PYTHONUNBUFFERED': '1', 'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TRITON_CACHE_DIR': str(directory / 'triton_cache'), 'TORCHINDUCTOR_CACHE_DIR': str(directory / 'inductor_cache'), 'VLLM_CACHE_ROOT': str(directory / 'vllm_cache'), 'VLLM_PLUGINS': '', 'PYTHONPATH': ''})
    cwd = directory
    if variant in ('DYNAMIC', 'HYBRID'):
        env.update({'VLLM_PLUGINS': 'mlp_w8_pilot', 'MLP_W8_PILOT': '1', 'MLP_W8_LAYER_IDS': 'all', 'MLP_W8_SINGLE_RESIDENT': '1', 'MLP_W8_PATH_POLICY': 'BOTH', 'MLP_W8_TENSOR_AUDIT': '0'})
    if variant == 'DYNAMIC':
        assert (QUIET_RUNTIME_ROOT / 'sitecustomize.py').is_file()
        env.update({'PYTHONPATH': ':'.join(map(str, (QUIET_RUNTIME_ROOT, QUIET_RUNTIME_ROOT, ROOT))), 'E5K_EXPECTED_VARIANT': 'DYNAMIC', 'E5L_ENFORCE': '1', 'E5L_EXPECTED_VARIANT': 'DYNAMIC', 'E5L_ROOT': str(ROOT), 'E5L_PLUGIN_FILE': str(QUIET_RUNTIME_ROOT / 'mlp_w8_pilot/__init__.py'), 'E5L_EXPECTED_SHA256': QUIET_RUNTIME_SHA})
        cwd = QUIET_RUNTIME_ROOT
    if variant == 'HYBRID':
        plugin = PREV / 'mlp_w8_pilot/__init__.py'
        env.update({'PYTHONPATH': ':'.join(map(str, (PREV, ROOT))), 'PERF_ROOT': str(ROOT), 'HYBRID_ROOT': str(PREV), 'HYBRID_BOOT_REQUIRED': '1', 'HYBRID_PLUGIN_SHA256': digest(plugin), 'MLP_W8_HYBRID': '1', 'MLP_W8_HYBRID_EAGER_AUDIT': '0', 'MLP_W8_HYBRID_GRAPH_AUDIT': '1', 'MODEL_ROOT': get_arg(command, '--model')})
        cwd = PREV
    return (env, cwd)


# ============================================================
# 5. API request helpers
# ============================================================

opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({})
)


def api(path, wire=None, timeout=300):

    req = urllib.request.Request(
        BASE + path,
        data=wire,
        headers={
            "Content-Type": "application/json"
        },
    )

    with opener.open(
        req,
        timeout=timeout,
    ) as response:

        body = json.loads(
            response.read()
        )

        return response.status, body


def ask(case, phase):

    started = time.perf_counter()

    status, body = api(
        "/v1/chat/completions",
        case["wire"],
    )

    elapsed = (
        time.perf_counter() - started
    )

    assert status == 200

    assert len(body["choices"]) == 1

    choice = body["choices"][0]

    answer = choice["message"]["content"]

    assert isinstance(answer, str)

    reason = choice["finish_reason"]

    assert reason in ("stop", "length"), reason

    usage = body["usage"]

    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0

    raw_exact, raw_relaxed = score_answer(
        answer,
        case["answers"],
    )

    truncated = reason == "length"

    result = {
        "phase": phase,

        **{
            k: v
            for k, v in case.items()
            if k != "wire"
        },

        "answer": answer,
        "normalized_answer": q.normalize(answer),

        "finish_reason": reason,

        "usage": usage,
        "http_status": status,

        "raw_exact": raw_exact,
        "raw_relaxed": raw_relaxed,

        "exact": raw_exact and not truncated,
        "relaxed": raw_relaxed and not truncated,

        "truncated": truncated,
        "error": None,

        "elapsed_ms": elapsed * 1000,
    }

    return result


def stop_owned(proc):

    if proc is None:
        return

    try:

        os.killpg(
            proc.pid,
            signal.SIGTERM,
        )

    except ProcessLookupError:

        pass

    try:

        proc.wait(timeout=30)

    except subprocess.TimeoutExpired:

        pass

    for _ in range(10):

        try:

            os.killpg(proc.pid, 0)

        except ProcessLookupError:

            break

        time.sleep(1)

    else:

        try:

            os.killpg(
                proc.pid,
                signal.SIGKILL,
            )

        except ProcessLookupError:

            pass

    proc.wait(timeout=15)


# ============================================================
# 6. Runtime identity audit
# ============================================================

def audit_identity(log, variant, env, ready_offset):
    text = log.read_text(errors='replace')
    assert 'Using V2 Model Runner' not in text
    assert 'RuntimeError: UVA is not available' not in text
    pids = {int(p) for p in re.findall('EngineCore pid=(\\d+)', text)}
    assert len(pids) == 1, pids
    pid = next(iter(pids))
    released = [line for line in text.splitlines() if '[MLP-W8-SINGLE] RELEASED' in line]
    result = {'enginecore_pid': pid, 'released_projections': len(released)}
    if variant == 'BF16':
        assert not released
        assert '[HYBRID-REGISTER]' not in text
        assert '[MLP-W8-PILOT] QUANTIZED' not in text
        result['plugin_disabled'] = True
    else:
        assert len(released) == 72
        pattern = re.compile('\\[MLP-W8-SINGLE\\] RELEASED\\s+\\S*language_model(?:\\.model)?\\.layers\\.(\\d+)\\.mlp\\.(gate_up_proj|down_proj)')
        pairs = [(int(layer), projection) for layer, projection in pattern.findall(text)]
        expected = {(i, projection) for i in range(36) for projection in ('gate_up_proj', 'down_proj')}
        assert Counter(pairs) == Counter(expected)
    if variant == 'DYNAMIC':
        relevant = [line for line in text.splitlines() if re.search(f'\\bpid(?:=|\\s+){pid}\\b', line, re.IGNORECASE) is not None and any((tag in line for tag in ('E5K-RUNTIME', 'E5L')))]
        identity_text = '\n'.join(relevant)
        assert 'DYNAMIC' in identity_text
        assert QUIET_RUNTIME_SHA in identity_text
        assert str(QUIET_RUNTIME_ROOT / 'mlp_w8_pilot/__init__.py') in identity_text
        assert '[HYBRID-REGISTER]' not in text
        result['identity_lines'] = relevant

        assert '[E5L-QUIET-BOOT]' in identity_text
        assert '[E5K-RUNTIME]' in identity_text
        assert '[E5L-QUIET-BOOT-FAIL]' not in text

        result['dynamic_variant'] = 'QUIET'
        result['original_plugin_sha256'] = LEGACY_SHA
        result['runtime_plugin_sha256'] = QUIET_RUNTIME_SHA
        result['runtime_plugin_path'] = str(
            QUIET_RUNTIME_ROOT / 'mlp_w8_pilot/__init__.py'
        )

    if variant == 'HYBRID':
        digest_value = env['HYBRID_PLUGIN_SHA256']
        plugin = (PREV / 'mlp_w8_pilot/__init__.py').resolve()
        for tag in ('HYBRID-BOOT', 'HYBRID-REGISTER'):
            marker = f'[{tag}] pid={pid} sha256={digest_value} path={plugin}'
            assert marker in text, marker
        captures = defaultdict(set)
        graph_pattern = f'\\[HYBRID-GRAPH\\] pid={pid} MLP graph=(\\d+) m=(\\d+) method=(\\w+) wg=(\\d+) wd=(\\d+)'
        for graph, m, method, wg, wd in re.findall(graph_pattern, text):
            captures[int(graph)].add((int(m), method, int(wg), int(wd)))
        assert captures
        post = log.read_bytes()[ready_offset:].decode(errors='replace')
        replay_ids = [int(g) for g in re.findall(f'\\[HYBRID-GRAPH\\] pid={pid} REPLAY graph=(\\d+)', post)]
        replay_methods = Counter()
        for g in replay_ids:
            for m, method, wg, wd in captures.get(g, set()):
                replay_methods[f'M={m}:{method}'] += 1
        result.update({'captured_hybrid_graphs': len(captures), 'measured_replay_calls': len(replay_ids), 'measured_replayed_mlp_records': dict(replay_methods)})
        print('HYBRID_REPLAY_COVERAGE', dict(replay_methods))
    return result


# ============================================================
# 7. Sequential and concurrent quality execution
# ============================================================

def run_phase(
    phase,
    variant,
    concurrency,
):

    print(
        f"\n========== {phase} {variant} "
        f"C={concurrency} ==========",
        flush=True,
    )

    require_idle()
    require_port_free()

    directory = WORK / phase

    directory.mkdir()

    env, cwd = make_env(
        variant,
        directory,
    )

    logfile = directory / "server.log"

    request_file = (
        directory / "requests.jsonl"
    )

    save(
        directory / "launch.json",
        {
            "command": command,
            "variant": variant,
            "concurrency": concurrency,
            "cwd": str(cwd),
            "runner": "V1",
            "cuda_visible_devices": GPU,
        },
    )

    rows = []
    proc = None

    try:

        with logfile.open("w") as f:

            proc = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            started = time.monotonic()
            last_notice = 0

            while True:

                if proc.poll() is not None:

                    raise RuntimeError((
                        "SERVER_EXIT",
                        phase,
                        proc.returncode,
                    ))

                elapsed = (
                    time.monotonic() - started
                )

                assert elapsed < 1200

                try:

                    _, response = api(
                        "/v1/models",
                        timeout=3,
                    )

                    if MODEL_NAME in {
                        r["id"]
                        for r in response["data"]
                    }:

                        break

                except Exception:

                    pass

                if elapsed - last_notice >= 20:

                    print(
                        phase,
                        f"startup={elapsed:.1f}s",
                        "GPU=", gpu_state(),
                        flush=True,
                    )

                    last_notice = elapsed

                time.sleep(2)

            print(
                "SERVER_READY",
                phase,
                gpu_state(),
                flush=True,
            )

            def persist(result):

                rows.append(result)

                with request_file.open(
                    "a"
                ) as output:

                    output.write(
                        json.dumps(
                            result,
                            ensure_ascii=False,
                        ) + "\n"
                    )

                    output.flush()

                print(
                    phase,
                    len(rows),
                    result["id"],
                    result["split"],
                    "exact=", result["exact"],
                    "relaxed=", result["relaxed"],
                    "truncated=", result["truncated"],
                    flush=True,
                )

            # Four identical warmup samples for every phase.

            for case in WARMUP:

                persist(
                    ask(case, phase)
                )

            measured_offset = (
                logfile.stat().st_size
            )

            if concurrency == 1:

                for case in MEASURED:

                    persist(
                        ask(case, phase)
                    )

            else:

                assert concurrency == 4

                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=4
                ) as pool:

                    for i in range(
                        0, len(MEASURED), 4
                    ):

                        group = MEASURED[i:i+4]

                        assert len(group) == 4

                        barrier = threading.Barrier(4)

                        def job(case):

                            barrier.wait(timeout=30)

                            return ask(
                                case, phase
                            )

                        futures = [
                            pool.submit(job, case)

                            for case in group
                        ]

                        # Persist in frozen cohort order.
                        # Requests themselves run concurrently.

                        for future in futures:

                            persist(
                                future.result()
                            )

            assert len(rows) == 68

            assert [
                r["id"] for r in rows
            ] == [
                r["id"] for r in WARMUP + MEASURED
            ]

            api("/v1/models")

            identity = audit_identity(
                logfile,
                variant,
                env,
                measured_offset,
            )

            save(
                directory / "identity.json",
                identity,
            )

            measured = [
                r for r in rows
                if r["split"] != "warmup"
            ]

            summary = {
                "phase": phase,
                "variant": variant,
                "concurrency": concurrency,

                "measured": len(measured),

                "exact": sum(
                    r["exact"] for r in measured
                ),

                "relaxed": sum(
                    r["relaxed"] for r in measured
                ),

                "truncated": sum(
                    r["truncated"] for r in measured
                ),

                "errors": sum(
                    r["error"] is not None
                    for r in measured
                ),

                "requests_sha256":
                    digest(request_file),

                "identity": identity,
            }

            save(
                directory / "summary.json",
                summary,
            )

            print(
                "PHASE_COMPLETE",
                json.dumps(summary),
                flush=True,
            )

            return measured, summary

    except BaseException:

        if logfile.exists():

            print(
                "\n".join(
                    logfile.read_text(
                        errors="replace"
                    ).splitlines()[-100:]
                )
            )

        raise

    finally:

        stop_owned(proc)

        # Wait for only this experiment's GPU state to settle.
        # Never terminate unrelated processes.

        for _ in range(30):

            used, util = gpu_state()

            if used <= 256 and util == 0:
                break

            time.sleep(1)

        require_idle()
        require_port_free()

        print(
            "OWNED_SERVER_CLEANUP_PASS",
            phase,
            flush=True,
        )


# ============================================================
# 8. Paired quality analysis
# ============================================================

def mcnemar_exact(lost, gained):

    n = lost + gained

    if n == 0:
        return 1.0

    k = min(lost, gained)

    return min(
        1.0,
        2.0 * sum(
            math.comb(n, i)
            for i in range(k + 1)
        ) / 2**n,
    )


def paired(a, b, metric):

    aa = {
        r["id"]: r for r in a
    }

    bb = {
        r["id"]: r for r in b
    }

    assert set(aa) == set(bb)

    assert len(aa) == 64

    quadrants = Counter()

    lost = []
    gained = []
    differences = []

    agreement = 0

    for key in aa:

        x = aa[key]
        y = bb[key]

        assert x["answers"] == y["answers"]

        xv = bool(x[metric])
        yv = bool(y[metric])

        quadrants[
            f"{int(xv)}{int(yv)}"
        ] += 1

        if xv and not yv:

            lost.append(key)

        if yv and not xv:

            gained.append(key)

        xnorm = q.normalize(
            x["answer"]
        )

        ynorm = q.normalize(
            y["answer"]
        )

        if xnorm == ynorm:

            agreement += 1

        else:

            differences.append({
                "id": key,
                "answers": x["answers"],
                "before": x["answer"],
                "after": y["answer"],
                "before_correct": xv,
                "after_correct": yv,
            })

    return {
        "metric": metric,

        "both_correct": quadrants["11"],
        "both_wrong": quadrants["00"],

        "lost": len(lost),
        "gained": len(gained),

        "net_correct_delta":
            len(gained) - len(lost),

        "normalized_answer_agreement":
            agreement,

        "mcnemar_exact_two_sided_p":
            mcnemar_exact(
                len(lost), len(gained)
            ),

        "lost_ids": lost,
        "gained_ids": gained,

        "different_answers": differences,
    }


# ============================================================
# 9. Execute four matched phases
# ============================================================

require_idle()

PLAN = (
    ("Q0", "BF16", 1),
    ("Q1", "DYNAMIC", 1),
    ("Q2", "HYBRID", 1),
    ("Q3", "HYBRID", 4),
)

RESULTS = {}
SUMMARIES = []



def validate_completed_phase(
    phase,
    variant,
    concurrency,
):

    directory = WORK / phase

    summary_path = directory / "summary.json"

    request_path = directory / "requests.jsonl"

    identity_path = directory / "identity.json"

    assert summary_path.is_file()
    assert request_path.is_file()
    assert identity_path.is_file()

    summary = read_json(summary_path)

    identity = read_json(identity_path)

    rows = read_jsonl(request_path)

    assert summary["phase"] == phase
    assert summary["variant"] == variant

    assert (
        summary["concurrency"] == concurrency
    )

    assert summary["requests_sha256"] == (
        digest(request_path)
    )

    assert summary["identity"] == identity

    expected_cases = WARMUP + MEASURED

    assert len(rows) == len(expected_cases) == 68

    assert len({
        row["id"] for row in rows
    }) == 68

    for row, case in zip(
        rows, expected_cases
    ):

        assert row["phase"] == phase

        for field in (
            "id",
            "split",
            "answers",
            "image_sha256",
            "payload_sha256",
        ):

            assert row[field] == case[field], (
                phase,
                row["id"],
                field,
            )

        assert row["error"] is None

        assert row["http_status"] == 200

        assert row["usage"]["prompt_tokens"] > 0

        assert row["usage"]["completion_tokens"] > 0

        assert row["finish_reason"] in (
            "stop", "length"
        )

        exact, relaxed = score_answer(
            row["answer"],
            row["answers"],
        )

        truncated = (
            row["finish_reason"] == "length"
        )

        assert row["raw_exact"] == exact
        assert row["raw_relaxed"] == relaxed

        assert row["truncated"] == truncated

        assert row["exact"] == (
            exact and not truncated
        )

        assert row["relaxed"] == (
            relaxed and not truncated
        )

        assert row["normalized_answer"] == (
            q.normalize(row["answer"])
        )

    measured = [
        row for row in rows
        if row["split"] != "warmup"
    ]

    assert len(measured) == 64

    assert summary["measured"] == 64

    assert summary["exact"] == sum(
        row["exact"] for row in measured
    )

    assert summary["relaxed"] == sum(
        row["relaxed"] for row in measured
    )

    assert summary["truncated"] == sum(
        row["truncated"] for row in measured
    )

    assert summary["errors"] == 0

    if variant == "BF16":

        assert identity["plugin_disabled"]

        assert identity[
            "released_projections"
        ] == 0

    else:

        assert identity[
            "released_projections"
        ] == 72

    if variant == "DYNAMIC":

        assert identity["identity_lines"]

    if variant == "HYBRID":

        assert identity[
            "captured_hybrid_graphs"
        ] > 0

    print(
        "COMPLETED_PHASE_VALIDATION_PASS",
        phase,
        "exact=", summary["exact"],
        "relaxed=", summary["relaxed"],
        flush=True,
    )

    return measured, summary


def resume_or_run(
    phase,
    variant,
    concurrency,
):

    directory = WORK / phase

    require_idle()
    require_port_free()

    if directory.exists():

        if (
            directory / "summary.json"
        ).is_file():

            # A completed phase must pass full validation.
            # Never silently discard or overwrite it.

            measured, summary = (
                validate_completed_phase(
                    phase,
                    variant,
                    concurrency,
                )
            )

            print(
                "RESUME_SKIP_COMPLETED",
                phase,
                flush=True,
            )

            return measured, summary

        # Archive only an incomplete phase owned
        # by this experiment.

        archive = WORK / (
            f"{phase}_incomplete_"
            f"{time.time_ns()}"
        )

        assert not archive.exists()

        directory.rename(archive)

        print(
            "INCOMPLETE_PHASE_ARCHIVED",
            archive,
            flush=True,
        )

    print(
        "RESUME_EXECUTE",
        phase,
        variant,
        concurrency,
        flush=True,
    )

    measured, summary = run_phase(
        phase,
        variant,
        concurrency,
    )

    checked, checked_summary = (
        validate_completed_phase(
            phase,
            variant,
            concurrency,
        )
    )

    assert checked == measured
    assert checked_summary == summary

    return checked, checked_summary


for phase, variant, concurrency in PLAN:


    measured, summary = resume_or_run(
        phase,
        variant,
        concurrency,
    )

    RESULTS[phase] = measured

    SUMMARIES.append(summary)

    save(
        WORK / "progress.json",
        SUMMARIES,
    )

assert len(SUMMARIES) == 4

assert sum(
    len(v)
    for v in RESULTS.values()
) == 256

RESULTS["HIST_BF16"] = [
    r for r in old_bf16
    if r["split"] != "warmup"
]

RESULTS["HIST_DYNAMIC"] = [
    r for r in old_dynamic
    if r["split"] != "warmup"
]

comparisons = (
    ("HIST_BF16", "Q0"),
    ("HIST_DYNAMIC", "Q1"),
    ("Q0", "Q1"),
    ("Q0", "Q2"),
    ("Q1", "Q2"),
    ("Q2", "Q3"),
)

PAIRS = {}

print(
    "\n========== PAIRED QUALITY RESULTS =========="
)

for before, after in comparisons:

    key = f"{before}_vs_{after}"

    PAIRS[key] = {}

    for metric in ("exact", "relaxed"):

        record = paired(
            RESULTS[before],
            RESULTS[after],
            metric,
        )

        PAIRS[key][metric] = record

        print(
            key,
            metric,
            "both_correct=", record["both_correct"],
            "both_wrong=", record["both_wrong"],
            "lost=", record["lost"],
            "gained=", record["gained"],
            "agreement=",
            record["normalized_answer_agreement"],
            "p=",
            record["mcnemar_exact_two_sided_p"],
            flush=True,
        )

print("\n========== FINAL QUALITY TABLE ==========")

print(
    "PHASE BACKEND    C  EXACT RELAXED"
    " TRUNC ERRORS"
)

for item in SUMMARIES:

    print(
        f"{item['phase']:5s} "
        f"{item['variant']:10s} "
        f"{item['concurrency']:1d} "
        f"{item['exact']:5d} "
        f"{item['relaxed']:7d} "
        f"{item['truncated']:5d} "
        f"{item['errors']:6d}"
    )

save(
    WORK / "quality_results.json",
    {
        "status":
            "COMPLETE_REVIEW_REQUIRED",

        "manifest_sha256": MANIFEST_SHA,
        "frozen_sha256": FROZEN_SHA,

        "formal_predictions": 256,
        "warmup_predictions": 16,

        "common_server_config": config,

        "summaries": SUMMARIES,
        "paired_comparisons": PAIRS,

        "limitations": [
            "64-case regression cohort, not full ChartQA.",
            "Concurrent HTTP requests do not guarantee a fixed physical M.",
            "Graph auditing is enabled for Hybrid quality runs.",
            "Request timing is not a formal backend performance comparison.",
            "Historical runs used a different model runner configuration.",
        ],
    },
)

print("KERNEL01_09C1_WORKLOAD_PASS")

