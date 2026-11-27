
import ast
import base64
import concurrent.futures
import hashlib
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time

from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(os.environ["HYBRID_ROOT"])

# Reuse the validated request helpers without executing
# the old Eager service controller.

source = (ROOT / "full_model_smoke.py").read_text()

tree = ast.parse(source)

startup = next(
    node for node in tree.body
    if isinstance(node, ast.With)
    and "socket.socket()" in (
        ast.get_source_segment(source, node) or ""
    )
)

prefix = "\n".join(
    source.splitlines()[:startup.lineno - 1]
)

exec(
    compile(prefix, "eager_helpers", "exec"),
    globals(),
)

assert callable(request_chat)
assert callable(gpu_state)

command = json.loads(
    (ROOT / "eager_server_command.json").read_text()
)

assert command.count("--enforce-eager") == 1
assert "--compilation-config" not in command

command.remove("--enforce-eager")

config = json.loads(
    (ROOT / "graph_compilation_config.json").read_text()
)

command.extend([
    "--compilation-config",
    json.dumps(config),
])

(ROOT / "compiled_server_command.json").write_text(
    json.dumps(command, indent=2)
)

print("COMPILED_SERVER_COMMAND", command)

with socket.socket() as sock:

    sock.bind(("127.0.0.1", PORT))

print("PORT_AVAILABLE", PORT)

server = None
monitor = None

request_offsets = {}

log_file = LOG.open("w")

telemetry_file = (
    ROOT / "gpu_telemetry.csv"
).open("w")


def server_text():

    return LOG.read_text(
        errors="replace"
    )


def record_request(label, messages, max_tokens):

    start = LOG.stat().st_size

    result = request_chat(
        label, messages,
        max_tokens=max_tokens,
    )

    end = LOG.stat().st_size

    request_offsets[label] = (
        start, end
    )

    REQUESTS.append(result)

    return result


try:

    monitor = subprocess.Popen(
        [
            "nvidia-smi", "-i", GPU,
            "--query-gpu=timestamp,power.draw,"
            "clocks.sm,clocks.mem,temperature.gpu,"
            "utilization.gpu,memory.used,"
            "clocks_event_reasons.sw_power_cap",
            "--format=csv,nounits",
            "-lms", "200",
        ],
        stdout=telemetry_file,
        stderr=subprocess.STDOUT,
    )

    server = subprocess.Popen(
        command,
        cwd=ROOT,
        env=os.environ.copy(),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    print("SERVER_PID", server.pid)

    started = time.monotonic()
    last_notice = 0

    while True:

        if server.poll() is not None:

            raise RuntimeError(
                f"Server exited: {server.returncode}"
            )

        elapsed = time.monotonic() - started

        if elapsed > 1200:

            raise TimeoutError(
                "Compiled server startup timeout"
            )

        try:

            models = request(
                "/v1/models",
                timeout=3,
            )

            ids = {
                item["id"]
                for item in models["data"]
            }

            if MODEL_NAME in ids:
                break

        except Exception:
            pass

        if elapsed - last_notice >= 15:

            print(
                f"STARTUP elapsed={elapsed:.1f}s "
                f"GPU={gpu_state()}",
                flush=True,
            )

            last_notice = elapsed

        time.sleep(2)

    startup_seconds = (
        time.monotonic() - started
    )

    ready_offset = LOG.stat().st_size

    print("SERVER_READY", startup_seconds)
    print("GPU_AFTER_STARTUP", gpu_state())

    # --------------------------------------------------------
    # Single-request decode
    # --------------------------------------------------------

    print("\n========== SINGLE TEXT ==========")

    record_request(
        "single_text",
        [{
            "role": "user",
            "content":
                "Explain in one short sentence "
                "why GPUs are useful for AI inference.",
        }],
        24,
    )

    # --------------------------------------------------------
    # Actual multimodal request
    # --------------------------------------------------------

    print("\n========== IMAGE REQUEST ==========")

    image = Image.new(
        "RGB", (224, 224), "white"
    )

    draw = ImageDraw.Draw(image)

    draw.rectangle(
        (0, 0, 111, 223),
        fill="red",
    )

    draw.rectangle(
        (112, 0, 223, 223),
        fill="blue",
    )

    image.save(
        ROOT / "test_image.png"
    )

    buffer = io.BytesIO()

    image.save(
        buffer, format="PNG"
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode()

    record_request(
        "image_request",
        [{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url":
                            "data:image/png;base64,"
                            + encoded,
                    },
                },
                {
                    "type": "text",
                    "text":
                        "What colors appear in this image?",
                },
            ],
        }],
        32,
    )

    # --------------------------------------------------------
    # Four simultaneous requests
    # --------------------------------------------------------

    print("\n========== CONCURRENT REQUESTS ==========")

    barrier = threading.Barrier(4)

    prompts = [
        "Briefly explain CUDA.",
        "Briefly explain matrix multiplication.",
        "Briefly explain model quantization.",
        "Briefly explain GPU memory bandwidth.",
    ]

    def job(i):

        barrier.wait(timeout=30)

        return request_chat(
            f"concurrent_{i}",
            [{
                "role": "user",
                "content": prompts[i],
            }],
            max_tokens=24,
        )

    start = LOG.stat().st_size

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=4
    ) as pool:

        futures = [
            pool.submit(job, i)
            for i in range(4)
        ]

        for future in futures:
            REQUESTS.append(future.result())

    request_offsets["concurrent"] = (
        start,
        LOG.stat().st_size,
    )

    assert len(REQUESTS) == 6

    assert server.poll() is None

    request("/v1/models")

    print("API_HEALTH_PASS")

    # --------------------------------------------------------
    # Preserve request evidence before graph validation
    # --------------------------------------------------------

    output = {
        "mode": "COMPILE_GRAPH",
        "startup_seconds": startup_seconds,
        "requests": REQUESTS,
        "request_offsets": request_offsets,
        "ready_offset": ready_offset,
        "gpu_before_shutdown": gpu_state(),
        "compilation_config": config,
    }

    (ROOT / "compiled_requests.json").write_text(
        json.dumps(
            output,
            ensure_ascii=False,
            indent=2,
        )
    )

    # --------------------------------------------------------
    # EngineCore identity
    # --------------------------------------------------------

    print("\n========== ENGINECORE IDENTITY ==========")

    text = server_text()

    pids = {
        int(v)
        for v in re.findall(
            r"EngineCore pid=(\d+)",
            text,
        )
    }

    assert len(pids) == 1, pids

    pid = next(iter(pids))

    expected_path = (
        ROOT / "mlp_w8_pilot/__init__.py"
    ).resolve()

    digest = hashlib.sha256(
        expected_path.read_bytes()
    ).hexdigest()

    assert digest == os.environ[
        "HYBRID_PLUGIN_SHA256"
    ]

    for tag in (
        "HYBRID-BOOT",
        "HYBRID-REGISTER",
    ):

        expected = (
            f"[{tag}] pid={pid} "
            f"sha256={digest} "
            f"path={expected_path}"
        )

        assert expected in text, tag

        print(tag, "PASS", pid)

    assert "[HYBRID-BOOT-FAIL]" not in text
    assert "Using V2 Model Runner" not in text

    assert (
        f"[HYBRID-GRAPH] pid={pid} INSTALLED"
        in text
    )

    print("ENGINECORE_IDENTITY_PASS")

    # --------------------------------------------------------
    # Full-model weight identity map
    # --------------------------------------------------------

    print("\n========== WEIGHT POINTER AUDIT ==========")

    pattern = re.compile(
        rf"\[HYBRID-GRAPH\] pid={pid} "
        r"WEIGHT layer=(\d+) "
        r"projection=(\w+) "
        r"q=(\d+) bytes=(\d+) meta=1"
    )

    weights = {}

    for layer, projection, ptr, size in (
        pattern.findall(text)
    ):

        key = (
            int(layer), projection
        )

        assert key not in weights

        weights[key] = {
            "pointer": int(ptr),
            "bytes": int(size),
        }

    layers = set(range(36))

    expected = {
        (layer, projection)
        for layer in layers
        for projection in (
            "gate_up_proj",
            "down_proj",
        )
    }

    assert set(weights) == expected

    pointers = {
        row["pointer"]
        for row in weights.values()
    }

    assert len(pointers) == 72

    weight_bytes = sum(
        row["bytes"]
        for row in weights.values()
    )

    assert weight_bytes == 36 * 151109632

    gate_map = {
        weights[layer, "gate_up_proj"]["pointer"]:
            layer
        for layer in layers
    }

    print("Resident projections:", len(weights))
    print("Resident weight GiB:", weight_bytes / 2**30)
    print("FULL_MODEL_WEIGHT_POINTER_PASS")

    # --------------------------------------------------------
    # Match successful captures to real MLP executions
    # --------------------------------------------------------

    print("\n========== CAPTURE AUDIT ==========")

    def graph_ids(event, value):

        return [
            int(v)
            for v in re.findall(
                rf"\[HYBRID-GRAPH\] pid={pid} "
                rf"{event} graph=(\d+)",
                value,
            )
        ]

    begins = graph_ids("BEGIN", text)
    ends = graph_ids("END", text)

    assert begins

    assert Counter(begins) == Counter(ends)
    assert all(v == 1 for v in Counter(ends).values())

    completed = set(ends)

    captures = defaultdict(list)

    pattern = re.compile(
        rf"\[HYBRID-GRAPH\] pid={pid} "
        r"MLP graph=(\d+) "
        r"m=(\d+) method=(\w+) "
        r"wg=(\d+) wd=(\d+)"
    )

    for graph, m, method, wg, wd in (
        pattern.findall(text)
    ):

        graph = int(graph)
        m = int(m)

        assert graph in completed

        wg = int(wg)
        wd = int(wd)

        assert wg in gate_map

        layer = gate_map[wg]

        assert wd == weights[
            layer, "down_proj"
        ]["pointer"]

        expected_method = POLICY["policy"].get(
            str(m), POLICY["fallback"]
        )

        assert 1 <= m <= POLICY["max_m"]
        assert method == expected_method

        captures[graph].append({
            "layer": layer,
            "m": m,
            "method": method,
        })

    assert captures, "No Hybrid MLP captured"

    capture_layers = defaultdict(set)

    for records in captures.values():

        for row in records:

            capture_layers[
                row["m"], row["method"]
            ].add(row["layer"])

    assert capture_layers[
        1, "A16_V7"
    ] == layers

    for m in (2, 4, 8):

        assert capture_layers[
            m, "A8_SS"
        ] == layers, (
            "Missing capture coverage", m
        )

    for (m, method), covered in sorted(
        capture_layers.items()
    ):

        print(
            f"CAPTURE_COVERAGE M={m} "
            f"{method} layers={len(covered)}"
        )

    print("HYBRID_CAPTURE_COVERAGE_PASS")

    # --------------------------------------------------------
    # Replay evidence during real requests
    # --------------------------------------------------------

    print("\n========== REAL REQUEST REPLAY AUDIT ==========")

    log_bytes = LOG.read_bytes()

    replay_results = {}

    for label, (start, end) in (
        request_offsets.items()
    ):

        segment = log_bytes[start:end].decode(
            errors="replace"
        )

        replays = graph_ids(
            "REPLAY", segment
        )

        assert replays, (
            "No Graph Replay observed",
            label,
        )

        assert set(replays) <= completed

        hybrid_graphs = {
            graph
            for graph in replays
            if graph in captures
        }

        assert hybrid_graphs

        covered = defaultdict(set)

        for graph in hybrid_graphs:

            for row in captures[graph]:

                covered[
                    row["m"], row["method"]
                ].add(row["layer"])

        all_layers = set().union(
            *covered.values()
        )

        assert all_layers == layers

        if label == "single_text":

            assert covered[
                1, "A16_V7"
            ] == layers

        if label == "concurrent":

            small_layers = set()

            for (m, method), subset in (
                covered.items()
            ):

                if (
                    m in (2, 4, 8)
                    and method == "A8_SS"
                ):

                    small_layers.update(subset)

            assert small_layers == layers, (
                "Concurrent CUTLASS graph "
                "coverage not achieved"
            )

        result = {
            "replay_calls": len(replays),
            "hybrid_graph_ids": sorted(hybrid_graphs),
            "coverage": [
                {
                    "m": m,
                    "method": method,
                    "layers": sorted(subset),
                }
                for (m, method), subset
                in sorted(covered.items())
            ],
        }

        replay_results[label] = result

        print(
            "REQUEST_REPLAY_PASS",
            label,
            json.dumps(result),
            flush=True,
        )

    # --------------------------------------------------------
    # Preserve compiled runtime evidence
    # --------------------------------------------------------

    result = {
        **output,
        "enginecore_pid": pid,
        "plugin_sha256": digest,
        "weight_bytes": weight_bytes,
        "resident_projections": len(weights),
        "completed_graphs": sorted(completed),
        "captured_mlp_records": sum(
            len(v) for v in captures.values()
        ),
        "captures": {
            str(k): v
            for k, v in captures.items()
        },
        "capture_coverage": [
            {
                "m": m,
                "method": method,
                "layers": sorted(covered),
            }
            for (m, method), covered
            in sorted(capture_layers.items())
        ],
        "request_replays": replay_results,
    }

    (ROOT / "compiled_model_results.json").write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n========== COMPILED MODEL SUMMARY ==========")

    print("EngineCore PID:", pid)
    print("Completed CUDA Graphs:", len(completed))
    print("Graphs containing Hybrid MLP:", len(captures))

    print(
        "Captured Hybrid MLP records:",
        result["captured_mlp_records"],
    )

    print("Successful requests:", len(REQUESTS))

    print("Graph V7 coverage: PASS")
    print("Graph CUTLASS Small coverage: PASS")
    print("Real request Graph Replay: PASS")

    print("KERNEL01_09B2_WORKLOAD_PASS")

except BaseException:

    print("\n========== SERVER LOG TAIL ==========")

    if LOG.exists():

        print(
            "\n".join(
                server_text().splitlines()[-160:]
            )
        )

    raise

finally:

    if server is not None:

        try:
            os.killpg(
                server.pid,
                signal.SIGTERM,
            )
        except ProcessLookupError:
            pass

        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass

        for _ in range(10):

            try:
                os.killpg(server.pid, 0)
            except ProcessLookupError:
                break

            time.sleep(1)

        else:

            try:
                os.killpg(
                    server.pid,
                    signal.SIGKILL,
                )
            except ProcessLookupError:
                pass

        server.wait(timeout=15)

    if monitor is not None:

        monitor.terminate()

        try:
            monitor.wait(timeout=5)
        except subprocess.TimeoutExpired:
            monitor.kill()
            monitor.wait()

    log_file.close()
    telemetry_file.close()

    print("OWNED_PROCESSES_CLEANUP_COMPLETE")

