
import base64
import concurrent.futures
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
import urllib.request

from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(os.environ["HYBRID_ROOT"])

MODEL = os.environ["MODEL_ROOT"]

GPU = os.environ["BENCH_GPU_UUID"]

PORT = int(os.environ["HYBRID_PORT"])

BASE = f"http://127.0.0.1:{PORT}"

MODEL_NAME = "qwen3-vl-hybrid"

LOG = ROOT / "server.log"

LAYERS = set(range(36))

REQUESTS = []

POLICY = json.loads(
    (ROOT / "runtime_policy.json").read_text()
)

EXEC_PATTERN = re.compile(
    r"\[HYBRID-EXEC\]\s+"
    r"layer=(\d+)\s+"
    r"m=(\d+)\s+"
    r"method=(\w+)"
)

RESIDENT_PATTERN = re.compile(
    r"\[HYBRID-RESIDENT\]\s+"
    r"layer=(\d+)\s+"
    r"bytes=(\d+)\s+"
    r"bf16_meta=1"
)


def request(path, payload=None, timeout=180):

    data = (
        None
        if payload is None
        else json.dumps(payload).encode()
    )

    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers={
            "Content-Type": "application/json"
        },
    )

    with urllib.request.urlopen(
        req, timeout=timeout
    ) as response:

        return json.loads(
            response.read()
        )


def log_text(offset=0):

    with LOG.open("rb") as f:

        f.seek(offset)

        return f.read().decode(
            "utf-8", errors="replace"
        )


def gpu_state():

    return subprocess.check_output(
        [
            "nvidia-smi", "-i", GPU,
            "--query-gpu=memory.used,"
            "utilization.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def request_chat(
    label,
    messages,
    max_tokens=16,
):

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "stream": False,
    }

    start = time.perf_counter()

    response = request(
        "/v1/chat/completions",
        payload,
        timeout=300,
    )

    seconds = time.perf_counter() - start

    choices = response["choices"]

    assert len(choices) == 1

    choice = choices[0]

    content = choice["message"]["content"]

    assert isinstance(content, str)
    assert content.strip(), response

    usage = response["usage"]

    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0

    record = {
        "label": label,
        "seconds": seconds,
        "usage": usage,
        "finish_reason": choice["finish_reason"],
        "content": content,
    }

    print(
        "REQUEST_PASS",
        json.dumps(
            record,
            ensure_ascii=False,
        ),
        flush=True,
    )

    return record


def audit_execution(text, label):

    records = []

    methods = Counter()

    layer_methods = defaultdict(set)

    shape_methods = defaultdict(set)

    for match in EXEC_PATTERN.finditer(text):

        layer = int(match.group(1))
        m = int(match.group(2))
        method = match.group(3)

        assert layer in LAYERS

        assert 1 <= m <= POLICY["max_m"]

        expected = POLICY["policy"].get(
            str(m), POLICY["fallback"]
        )

        assert method == expected, (
            layer, m, method, expected
        )

        records.append({
            "layer": layer,
            "m": m,
            "method": method,
        })

        methods[method] += 1

        layer_methods[method].add(layer)

        shape_methods[m].add(method)

    assert records, (
        f"No runtime execution records: {label}"
    )

    covered = {
        r["layer"] for r in records
    }

    assert covered == LAYERS, (
        label, "Missing layers",
        sorted(LAYERS - covered),
    )

    print(
        f"EXECUTION_AUDIT_PASS {label} "
        f"layers={len(covered)} "
        f"calls={len(records)}"
    )

    print(
        "ACTUAL_METHODS",
        dict(methods)
    )

    print(
        "ACTUAL_SHAPES",
        {
            str(m): sorted(v)
            for m, v in
            sorted(shape_methods.items())
        },
    )

    return {
        "label": label,
        "records": records,
        "method_counts": dict(methods),
        "method_layers": {
            k: sorted(v)
            for k, v in layer_methods.items()
        },
    }


# ============================================================
# 4. Ensure the chosen port is not already occupied
# ============================================================

with socket.socket() as sock:

    sock.bind(("127.0.0.1", PORT))

print(f"PORT_AVAILABLE {PORT}")

assert Path(MODEL, "config.json").is_file()

command = [
    sys.executable,
    "-m",
    "vllm.entrypoints.openai.api_server",

    "--model", MODEL,
    "--served-model-name", MODEL_NAME,

    "--host", "127.0.0.1",
    "--port", str(PORT),

    "--dtype", "bfloat16",
    "--tensor-parallel-size", "1",
    "--pipeline-parallel-size", "1",

    "--enforce-eager",

    "--max-model-len", "4096",
    "--max-num-batched-tokens", "2048",
    "--max-num-seqs", "8",

    "--enable-chunked-prefill",

    "--gpu-memory-utilization", "0.85",

    "--limit-mm-per-prompt",
    json.dumps({
        "image": 1,
        "video": 0,
    }),
]

(ROOT / "server_command.json").write_text(
    json.dumps(command, indent=2)
)

print(
    "SERVER_COMMAND",
    json.dumps(command),
    flush=True,
)

server = None
monitor = None

server_file = LOG.open("w")

telemetry_file = (
    ROOT / "gpu_telemetry.csv"
).open("w")

result = {}

try:

    # ========================================================
    # 5. Start isolated vLLM service
    # ========================================================

    monitor = subprocess.Popen(
        [
            "nvidia-smi",
            "-i", GPU,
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
        stdout=server_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    print(
        "SERVER_PID", server.pid,
        flush=True,
    )

    # ========================================================
    # 6. Wait until actual API is available
    # ========================================================

    start = time.monotonic()

    last_notice = 0

    while True:

        if server.poll() is not None:

            raise RuntimeError(
                f"Server exited: {server.returncode}"
            )

        elapsed = time.monotonic() - start

        if elapsed > 900:

            raise TimeoutError(
                "Server startup exceeded 900 seconds"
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

    startup_seconds = time.monotonic() - start

    print(
        f"SERVER_READY seconds={startup_seconds:.3f}",
        flush=True,
    )

    print(
        "GPU_AFTER_STARTUP",
        gpu_state(),
        flush=True,
    )

    # Separate actual API request execution
    # from model initialization / profiling calls.

    ready_offset = LOG.stat().st_size

    # ========================================================
    # 7. Single text request
    # ========================================================

    print("\n========== TEXT REQUEST ==========")

    offset = LOG.stat().st_size

    record = request_chat(
        "single_text",
        [
            {
                "role": "user",
                "content":
                    "Explain in one short sentence "
                    "why GPUs are useful for AI inference.",
            }
        ],
        max_tokens=24,
    )

    REQUESTS.append(record)

    single_audit = audit_execution(
        log_text(offset),
        "SINGLE_TEXT",
    )

    # Single-token decode and multi-token processing
    # must both execute in all 36 layers.

    v7_layers = set(
        single_audit["method_layers"].get(
            "A16_V7", []
        )
    )

    a8_layers = {
        r["layer"]
        for r in single_audit["records"]
        if r["method"].startswith("A8_")
    }

    assert v7_layers == LAYERS, (
        "Single-token V7 path not observed in all layers",
        sorted(v7_layers),
    )

    assert a8_layers == LAYERS, (
        "W8A8 path not observed in all layers",
        sorted(a8_layers),
    )

    print("FULL_36_LAYER_V7_PASS")
    print("FULL_36_LAYER_W8A8_PASS")

    # ========================================================
    # 8. Actual multimodal image request
    # ========================================================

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

    image.save(ROOT / "test_image.png")

    buffer = io.BytesIO()

    image.save(buffer, format="PNG")

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode()

    offset = LOG.stat().st_size

    record = request_chat(
        "image_request",
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url":
                                "data:image/png;base64,"
                                + encoded
                        },
                    },
                    {
                        "type": "text",
                        "text":
                            "What colors appear in this image?",
                    },
                ],
            }
        ],
        max_tokens=16,
    )

    REQUESTS.append(record)

    image_audit = audit_execution(
        log_text(offset),
        "IMAGE_REQUEST",
    )

    # ========================================================
    # 9. Concurrent request smoke test
    # ========================================================

    print("\n========== CONCURRENT REQUESTS ==========")

    barrier = threading.Barrier(4)

    prompts = [
        "Briefly explain CUDA.",
        "Briefly explain matrix multiplication.",
        "Briefly explain model quantization.",
        "Briefly explain GPU memory bandwidth.",
    ]

    def concurrent_job(i):

        barrier.wait(timeout=30)

        return request_chat(
            f"concurrent_{i}",
            [
                {
                    "role": "user",
                    "content": prompts[i],
                }
            ],
            max_tokens=16,
        )

    offset = LOG.stat().st_size

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=4
    ) as pool:

        futures = [
            pool.submit(concurrent_job, i)
            for i in range(4)
        ]

        for future in futures:

            REQUESTS.append(
                future.result()
            )

    concurrent_audit = audit_execution(
        log_text(offset),
        "CONCURRENT_REQUESTS",
    )

    # ========================================================
    # 10. Validate all 36 resident weight pairs
    # ========================================================

    print("\n========== FULL MODEL WEIGHT AUDIT ==========")

    text = log_text()

    resident = Counter()

    for match in RESIDENT_PATTERN.finditer(text):

        layer = int(match.group(1))
        size = int(match.group(2))

        assert layer in LAYERS

        assert size == 151109632

        resident[layer] += 1

    assert set(resident) == LAYERS

    assert all(
        count == 1
        for count in resident.values()
    )

    projection_pattern = re.compile(
        r"(?:^|\.)language_model"
        r"(?:\.model)?"
        r"\.layers\.(\d+)\.mlp\."
        r"(gate_up_proj|down_proj)$"
    )

    quantized = Counter()
    released = Counter()

    for line in text.splitlines():

        if (
            "[MLP-W8-PILOT] QUANTIZED"
            in line
        ):

            token = line.split(
                "[MLP-W8-PILOT] QUANTIZED",
                1,
            )[1].strip().split()[0]

            match = projection_pattern.search(
                token
            )

            assert match is not None, line

            quantized[
                int(match.group(1)),
                match.group(2),
            ] += 1

        if (
            "[MLP-W8-SINGLE] RELEASED"
            in line
        ):

            token = line.split(
                "[MLP-W8-SINGLE] RELEASED",
                1,
            )[1].strip().split()[0]

            match = projection_pattern.search(
                token
            )

            assert match is not None, line

            released[
                int(match.group(1)),
                match.group(2),
            ] += 1

    expected_projections = {
        (layer, projection)

        for layer in LAYERS

        for projection in (
            "gate_up_proj",
            "down_proj",
        )
    }

    assert quantized == Counter(
        expected_projections
    ), quantized

    assert released == Counter(
        expected_projections
    ), released

    weight_bytes = (
        len(resident) * 151109632
    )

    print(
        "Quantized projections:",
        len(quantized),
    )

    print(
        "Released BF16 projections:",
        len(released),
    )

    print(
        "Verified resident MLP layers:",
        len(resident),
    )

    print(
        "Total INT8 + Scale bytes:",
        weight_bytes,
    )

    print(
        "Total INT8 + Scale GiB:",
        weight_bytes / 2**30,
    )

    print("FULL_MODEL_WEIGHT_AUDIT_PASS")

    # ========================================================
    # 11. Combined post-readiness execution audit
    # ========================================================

    actual_audit = audit_execution(
        log_text(ready_offset),
        "ALL_REAL_REQUESTS",
    )

    assert len(REQUESTS) == 6

    assert server.poll() is None

    models = request("/v1/models")

    print("FINAL_API_HEALTH_PASS")

    result = {
        "startup_seconds": startup_seconds,
        "mode": "EAGER",
        "model": MODEL,
        "port": PORT,

        "quantized_projections": len(quantized),
        "released_bf16_projections": len(released),
        "resident_layers": sorted(resident),
        "resident_weight_bytes": weight_bytes,

        "requests": REQUESTS,

        "single_audit": single_audit,
        "image_audit": image_audit,
        "concurrent_audit": concurrent_audit,
        "actual_audit": actual_audit,

        "gpu_before_shutdown": gpu_state(),
        "policy": POLICY,
    }

    (ROOT / "full_model_results.json").write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n========== FULL MODEL SUMMARY ==========")

    print("Model layers:", len(resident))
    print("INT8 projections:", len(quantized))
    print("Released BF16 projections:", len(released))
    print("Successful API requests:", len(REQUESTS))

    print(
        "Actual MLP execution records:",
        len(actual_audit["records"]),
    )

    print(
        "Actual backend methods:",
        actual_audit["method_counts"],
    )

    print(
        "GPU before shutdown:",
        result["gpu_before_shutdown"],
    )

    print("Text inference: PASS")
    print("Multimodal inference: PASS")
    print("Concurrent request smoke test: PASS")
    print("All-layer dispatch validation: PASS")

    print("KERNEL01_09B1_WORKLOAD_PASS")

except BaseException:

    print("\n========== SERVER LOG TAIL ==========")

    if LOG.exists():

        print(
            "\n".join(
                log_text().splitlines()[-150:]
            )
        )

    raise

finally:

    # ========================================================
    # 12. Clean up only the process group created here
    # ========================================================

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

        # Ensure spawned engine workers do not remain.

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

    server_file.close()
    telemetry_file.close()

    print("OWNED_PROCESSES_CLEANUP_COMPLETE")

