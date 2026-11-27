
import base64
import concurrent.futures
import hashlib
import io
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw


WORK = Path(__file__).resolve().parent
ROOT = WORK.parent

QUALITY = ROOT / "kernel01_09c1_resume_ZNSOv0"
QUIET = ROOT / "kernel01_09c1_dynamic_quiet_ZNSOv0"
HYBRID = ROOT / "kernel01_09b2_vKRF0Z"

GPU = "GPU-REPLACE_WITH_LOCAL_UUID"

PORT = 8019
BASE = f"http://127.0.0.1:{PORT}"

QUIET_SHA = (
    "0579d1784cad8c79534343d07be658a292"
    "e74e368749f84491d9edfb92294183"
)

QUALITY_SHA = (
    "f23c9464a3e59f7bf766b1657041f081a"
    "325164e81800f888c3f6085c402e9b2"
)

VARIANTS = {
    "B0": ("BF16", False),
    "B1": ("BF16", True),
    "B2": ("DYNAMIC", True),
    "B3": ("HYBRID", False),
    "B4": ("HYBRID", True),
}

# Workload, concurrency, measured waves, output length.
CONFIGS = (
    ("TEXT", 1, 3, 48),
    ("TEXT", 4, 3, 48),
    ("TEXT", 8, 3, 48),
    ("IMAGE", 1, 2, 32),
    ("IMAGE", 4, 2, 32),
)

PLAN = [
    (1, arm)
    for arm in VARIANTS
] + [
    (2, arm)
    for arm in reversed(VARIANTS)
]

opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({})
)


def digest(p):
    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text())


def save(p, obj):

    p = Path(p)

    tmp = p.with_suffix(
        p.suffix + ".tmp"
    )

    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
        )
    )

    tmp.replace(p)


def percentile(values, q):

    values = sorted(values)

    assert values

    i = (len(values) - 1) * q

    a = math.floor(i)
    b = math.ceil(i)

    return (
        values[a]
        + (values[b] - values[a]) * (i - a)
    )


def gpu_state():

    raw = subprocess.check_output(
        [
            "nvidia-smi", "-i", GPU,
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )

    return tuple(
        int(x.strip())
        for x in raw.split(",")
    )


def wait_idle(timeout=90):

    deadline = time.monotonic() + timeout

    while True:

        used, util = gpu_state()

        if used <= 256 and util == 0:

            print(
                f"GPU_IDLE {used} MiB {util}%",
                flush=True,
            )

            return

        if time.monotonic() >= deadline:
            raise RuntimeError(
                ("GPU_NOT_IDLE", used, util)
            )

        time.sleep(1)


def wait_port(timeout=90):

    deadline = time.monotonic() + timeout

    while True:

        try:

            with socket.socket() as s:

                s.setsockopt(
                    socket.SOL_SOCKET,
                    socket.SO_REUSEADDR,
                    1,
                )

                s.bind(("127.0.0.1", PORT))
                s.listen(1)

            return

        except OSError:

            if time.monotonic() >= deadline:
                raise

            time.sleep(1)


def get_arg(cmd, key):

    return cmd[cmd.index(key) + 1]


# ============================================================
# 1. Provenance and matched configuration
# ============================================================

print("========== PERFORMANCE PROVENANCE ==========")

assert digest(
    QUALITY / "quality_results_qualified.json"
) == QUALITY_SHA

assert digest(
    QUIET / "mlp_w8_pilot/__init__.py"
) == QUIET_SHA

quality = read_json(
    QUALITY / "quality_results_qualified.json"
)

assert quality["formal_predictions"] == 256

expected_quality = {
    "Q0": (42, 46),
    "Q1": (43, 48),
    "Q2": (41, 46),
    "Q3": (41, 47),
}

for s in quality["summaries"]:

    assert (
        s["exact"],
        s["relaxed"],
    ) == expected_quality[s["phase"]]

    assert s["errors"] == 0
    assert s["truncated"] == 0

probe = read_json(
    QUIET / "quiet_probe_results.json"
)

assert len(probe["checks"]) == 72

assert all(
    r["exact"] == r["total"]
    for r in probe["checks"]
)

hybrid_reference = read_json(
    HYBRID / "compiled_model_results.json"
)

assert hybrid_reference[
    "resident_projections"
] == 72

HYBRID_SHA = digest(
    HYBRID / "mlp_w8_pilot/__init__.py"
)

assert HYBRID_SHA == hybrid_reference[
    "plugin_sha256"
]

common = read_json(
    QUALITY / "common_command.json"
)

assert get_arg(
    common, "--port"
) == str(PORT)

assert get_arg(
    common, "--max-model-len"
) == "4096"

assert get_arg(
    common, "--max-num-batched-tokens"
) == "2048"

assert get_arg(
    common, "--max-num-seqs"
) == "8"

assert get_arg(
    common, "--dtype"
) == "bfloat16"

MODEL_NAME = get_arg(
    common, "--served-model-name"
)

MODEL_ROOT = get_arg(
    common, "--model"
)

assert Path(
    MODEL_ROOT, "config.json"
).is_file()

compile_config = json.loads(
    get_arg(common, "--compilation-config")
)

assert compile_config["cudagraph_capture_sizes"] == [
    1, 2, 4, 8
]

assert compile_config["cudagraph_mode"] == (
    "FULL_AND_PIECEWISE"
)

# Freeze prefix caching policy for all arms.

for key in (
    "--enable-prefix-caching",
    "--no-enable-prefix-caching",
):

    while key in common:
        common.remove(key)

common.append("--no-enable-prefix-caching")

save(
    WORK / "matched_configuration.json",
    {
        "common_command": common,
        "compile_config": compile_config,
        "gpu": GPU,
        "runner": "V1",
        "variants": VARIANTS,
        "workloads": CONFIGS,
        "plan": PLAN,
        "quiet_sha256": QUIET_SHA,
        "hybrid_sha256": HYBRID_SHA,
        "quality_sha256": QUALITY_SHA,
    },
)

print("MATCHED_PROVENANCE_PASS")


def make_command(compiled):

    cmd = list(common)

    if not compiled:

        i = cmd.index(
            "--compilation-config"
        )

        del cmd[i:i+2]

        cmd.append("--enforce-eager")

    return cmd


def make_env(arm, directory):

    variant, compiled = VARIANTS[arm]

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith((
            "MLP_W8_",
            "E5K_",
            "E5L_",
            "HYBRID_",
            "VLLM_",
            "TORCH_LOGS",
            "TORCHDYNAMO_",
        ))
    }

    hf_home = Path.home() / "llm/hf_cache"

    cache = WORK / "caches" / arm

    cache.mkdir(
        parents=True,
        exist_ok=True,
    )

    env.update({
        "CUDA_VISIBLE_DEVICES": GPU,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",

        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_WSL2_ENABLE_PIN_MEMORY": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",

        "HF_HOME": str(hf_home),
        "HF_HUB_CACHE": str(hf_home / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(hf_home / "hub"),
        "TRANSFORMERS_CACHE": str(hf_home / "hub"),

        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",

        "MODEL_ROOT": MODEL_ROOT,

        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",

        "TRITON_CACHE_DIR":
            str(cache / "triton"),

        "TORCHINDUCTOR_CACHE_DIR":
            str(cache / "inductor"),

        "VLLM_CACHE_ROOT":
            str(cache / "vllm"),

        "VLLM_PLUGINS": "",
        "PYTHONPATH": "",
    })

    cwd = directory

    if variant != "BF16":

        env.update({
            "VLLM_PLUGINS": "mlp_w8_pilot",

            "MLP_W8_PILOT": "1",
            "MLP_W8_LAYER_IDS": "all",
            "MLP_W8_SINGLE_RESIDENT": "1",
            "MLP_W8_PATH_POLICY": "BOTH",
            "MLP_W8_TENSOR_AUDIT": "0",

            "MLP_W8_HYBRID_EAGER_AUDIT": "0",
            "MLP_W8_HYBRID_GRAPH_AUDIT": "0",
        })

    if variant == "DYNAMIC":

        env.update({
            "PYTHONPATH":
                f"{QUIET}:{ROOT}",

            "E5K_EXPECTED_VARIANT": "DYNAMIC",

            "E5L_ENFORCE": "1",
            "E5L_EXPECTED_VARIANT": "DYNAMIC",
            "E5L_ROOT": str(ROOT),

            "E5L_PLUGIN_FILE": str(
                QUIET / "mlp_w8_pilot/__init__.py"
            ),

            "E5L_EXPECTED_SHA256": QUIET_SHA,
        })

        cwd = QUIET

    if variant == "HYBRID":

        env.update({
            "PYTHONPATH":
                f"{HYBRID}:{ROOT}",

            "PERF_ROOT": str(ROOT),
            "HYBRID_ROOT": str(HYBRID),

            "HYBRID_BOOT_REQUIRED": "1",

            "HYBRID_PLUGIN_SHA256":
                HYBRID_SHA,

            "MLP_W8_HYBRID": "1",
        })

        cwd = HYBRID

    return env, cwd


# ============================================================
# 2. Frozen text and image workloads
# ============================================================

TOPICS = (
    "GPU memory bandwidth",
    "CUDA thread blocks",
    "matrix multiplication",
    "model quantization",
    "continuous batching",
    "attention mechanisms",
    "GPU memory allocation",
    "transformer inference",
)

IMAGE = Image.new(
    "RGB", (224, 224), "white"
)

draw = ImageDraw.Draw(IMAGE)

draw.rectangle(
    (0, 0, 111, 223),
    fill="red",
)

draw.rectangle(
    (112, 0, 223, 223),
    fill="blue",
)

IMAGE.save(WORK / "benchmark_image.png")

buffer = io.BytesIO()

IMAGE.save(buffer, format="PNG")

IMAGE_URL = (
    "data:image/png;base64,"
    + base64.b64encode(
        buffer.getvalue()
    ).decode()
)


def make_payload(
    workload, concurrency, wave, lane, tokens
):

    topic = TOPICS[lane % len(TOPICS)]

    tag = (
        f"Task {workload}-{concurrency}-"
        f"{wave}-{lane}."
    )

    if workload == "TEXT":

        content = (
            f"{tag} Explain {topic} "
            "in a clear technical paragraph. "
            "Include its role in AI inference."
        )

    else:

        content = [
            {
                "type": "image_url",
                "image_url": {
                    "url": IMAGE_URL
                },
            },
            {
                "type": "text",
                "text": (
                    f"{tag} Describe the colors "
                    "and spatial arrangement "
                    "of this image in detail."
                ),
            },
        ]

    return {
        "model": MODEL_NAME,

        "messages": [{
            "role": "user",
            "content": content,
        }],

        "temperature": 0,
        "seed": 20261125,

        "max_tokens": tokens,
        "ignore_eos": True,

        "stream": True,

        "stream_options": {
            "include_usage": True,
        },
    }


def get_json(path):

    with opener.open(
        BASE + path,
        timeout=5,
    ) as response:

        return json.loads(
            response.read()
        )


# ============================================================
# 3. Streaming request timing
# ============================================================

def stream_request(payload):

    wire = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()

    request = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=wire,
        headers={
            "Content-Type":
                "application/json",
        },
    )

    started = time.perf_counter()

    content_times = []
    contents = []

    usage = None
    finish_reason = None

    saw_done = False

    with opener.open(
        request,
        timeout=300,
    ) as response:

        assert response.status == 200

        for line in response:

            now = time.perf_counter()

            line = line.decode(
                "utf-8"
            ).strip()

            if not line.startswith(
                "data:"
            ):

                continue

            data = line[5:].strip()

            if data == "[DONE]":

                saw_done = True
                break

            chunk = json.loads(data)

            assert "error" not in chunk, chunk

            if chunk.get("usage"):

                usage = chunk["usage"]

            for choice in chunk.get(
                "choices", []
            ):

                delta = choice.get(
                    "delta", {}
                )

                content = delta.get(
                    "content"
                )

                if isinstance(
                    content, str
                ) and content:

                    content_times.append(
                        now
                    )

                    contents.append(
                        content
                    )

                if choice.get(
                    "finish_reason"
                ) is not None:

                    finish_reason = choice[
                        "finish_reason"
                    ]

    ended = time.perf_counter()

    assert saw_done
    assert usage is not None
    assert content_times

    assert usage["completion_tokens"] == (
        payload["max_tokens"]
    ), usage

    assert usage["prompt_tokens"] > 0

    assert finish_reason == "length", (
        finish_reason, usage
    )

    output_tokens = usage[
        "completion_tokens"
    ]

    # Client-visible content TTFT.
    ttft = (
        content_times[0] - started
    ) * 1000

    # TPOT estimate using total generated tokens.
    tpot = (
        content_times[-1]
        - content_times[0]
    ) * 1000 / max(
        output_tokens - 1, 1
    )

    gaps = [
        (b - a) * 1000

        for a, b in zip(
            content_times,
            content_times[1:],
        )
    ]

    text = "".join(contents)

    return {
        "payload_sha256":
            hashlib.sha256(wire).hexdigest(),

        "started": started,
        "ended": ended,

        "prompt_tokens":
            usage["prompt_tokens"],

        "completion_tokens":
            output_tokens,

        "content_events":
            len(content_times),

        "ttft_ms": ttft,
        "tpot_ms": tpot,

        "e2e_ms":
            (ended - started) * 1000,

        "content_gap_ms": gaps,

        "finish_reason": finish_reason,

        "output_sha256":
            hashlib.sha256(
                text.encode()
            ).hexdigest(),

        "output": text,
    }


def run_wave(
    workload, concurrency, wave, tokens
):

    barrier = threading.Barrier(
        concurrency
    )

    def job(lane):

        payload = make_payload(
            workload,
            concurrency,
            wave,
            lane,
            tokens,
        )

        barrier.wait(timeout=30)

        r = stream_request(payload)

        r.update({
            "workload": workload,
            "concurrency": concurrency,
            "wave": wave,
            "lane": lane,
        })

        return r

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=concurrency
    ) as pool:

        futures = [
            pool.submit(job, lane)

            for lane in range(concurrency)
        ]

        rows = [
            f.result() for f in futures
        ]

    duration = (
        max(r["ended"] for r in rows)
        - min(r["started"] for r in rows)
    )

    assert duration > 0

    result = {
        "workload": workload,
        "concurrency": concurrency,
        "wave": wave,

        "duration_s": duration,

        "output_tokens": sum(
            r["completion_tokens"]
            for r in rows
        ),

        "requests": rows,
    }

    result["output_tok_s"] = (
        result["output_tokens"] / duration
    )

    return result


# ============================================================
# 4. Owned process management and runtime identity
# ============================================================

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


def audit_server(log, arm):

    variant, compiled = VARIANTS[arm]

    text = log.read_text(
        errors="replace"
    )

    assert "Using V2 Model Runner" not in text
    assert "UVA is not available" not in text

    pids = {
        int(p)
        for p in re.findall(
            r"EngineCore pid=(\d+)",
            text,
        )
    }

    assert len(pids) == 1, pids

    pid = next(iter(pids))

    release_pattern = (
        r"\[MLP-W8-SINGLE\] RELEASED\s+"
        r"\S*language_model"
        r"(?:\.model)?"
        r"\.layers\.(\d+)\.mlp\."
        r"(gate_up_proj|down_proj)"
    )

    released = [
        (int(layer), projection)

        for layer, projection
        in re.findall(
            release_pattern, text
        )
    ]

    if variant == "BF16":

        assert not released
        assert "[HYBRID-REGISTER]" not in text
        assert "[MLP-W8-PILOT] QUANTIZED" not in text

    else:

        expected = {
            (i, projection)

            for i in range(36)

            for projection in (
                "gate_up_proj",
                "down_proj",
            )
        }

        assert Counter(
            released
        ) == Counter(expected)

    if variant == "DYNAMIC":

        assert (
            f"PID={pid} "
            f"PATH={QUIET}/mlp_w8_pilot/__init__.py "
            f"SHA256={QUIET_SHA}"
        ) in text

        assert "[HYBRID-REGISTER]" not in text

    if variant == "HYBRID":

        for tag in (
            "HYBRID-BOOT",
            "HYBRID-REGISTER",
        ):

            assert (
                f"[{tag}] pid={pid} "
                f"sha256={HYBRID_SHA} "
                f"path={HYBRID}/mlp_w8_pilot/__init__.py"
            ) in text

    # No hot-path diagnostic logging.

    for marker in (
        "[MLP-W8-PILOT] EXECUTED",
        "[HYBRID-EXEC]",
        "[HYBRID-GRAPH]",
        "[HYBRID-RESIDENT]",
    ):

        assert marker not in text, marker

    compile_evidence = [
        line for line in text.splitlines()

        if re.search(
            r"torch\.compile (?:takes|took)"
            r"|Dynamo bytecode transform"
            r"|Compiling a graph for"
            r"|Directly load the compiled graph"
            r"|loaded compiled",
            line,
            re.I,
        )
    ]

    graph_evidence = [
        line for line in text.splitlines()

        if re.search(
            r"Graph capturing finished"
            r"|Capturing CUDA graphs",
            line,
            re.I,
        )
    ]

    if compiled:

        assert compile_evidence, (
            "Missing compiler evidence", arm
        )

        assert graph_evidence, (
            "Missing capture evidence", arm
        )

    else:

        assert not graph_evidence

    memory_lines = [
        line for line in text.splitlines()

        if re.search(
            r"model loading took"
            r"|available kv cache"
            r"|gpu kv cache size"
            r"|peak activation"
            r"|cudagraph memory"
            r"|graph capturing finished",
            line,
            re.I,
        )
    ]

    return {
        "enginecore_pid": pid,
        "released_projections":
            len(released),

        "compile_evidence":
            compile_evidence,

        "graph_evidence":
            graph_evidence,

        "memory_lines":
            memory_lines,
    }


# ============================================================
# 5. Run one isolated service phase
# ============================================================

def run_phase(round_id, arm):

    name = f"R{round_id}_{arm}"

    directory = WORK / name

    if directory.exists():

        summary_path = (
            directory / "phase_results.json"
        )

        if summary_path.is_file():

            result = read_json(
                summary_path
            )

            assert result["arm"] == arm
            assert result["round"] == round_id

            assert result[
                "raw_sha256"
            ] == digest(
                directory / "waves.jsonl"
            )

            assert result[
                "measured_requests"
            ] == 49

            print(
                "RESUME_SKIP_COMPLETED",
                name,
                flush=True,
            )

            return result

        archive = WORK / (
            name + "_incomplete_"
            + str(time.time_ns())
        )

        directory.rename(archive)

    wait_idle()
    wait_port()

    directory.mkdir()

    variant, compiled = VARIANTS[arm]

    command = make_command(compiled)

    env, cwd = make_env(
        arm, directory
    )

    save(
        directory / "launch.json",
        {
            "arm": arm,
            "variant": variant,
            "compiled": compiled,
            "command": command,
            "cwd": str(cwd),
            "runner": "V1",
            "gpu": GPU,
        },
    )

    log = directory / "server.log"

    telemetry = (
        directory / "gpu_telemetry.csv"
    )

    raw = directory / "waves.jsonl"

    server = None
    monitor = None

    waves = []
    warmup_count = 0

    print(
        f"\n========== {name} "
        f"{variant} compiled={compiled} ==========",
        flush=True,
    )

    try:

        with (
            log.open("w") as log_file,
            telemetry.open("w") as tele_file,
        ):

            monitor = subprocess.Popen(
                [
                    "nvidia-smi", "-i", GPU,

                    "--query-gpu="
                    "timestamp,power.draw,"
                    "clocks.sm,clocks.mem,"
                    "temperature.gpu,"
                    "utilization.gpu,memory.used,"
                    "clocks_event_reasons.sw_power_cap",

                    "--format=csv,nounits",
                    "-lms", "200",
                ],
                stdout=tele_file,
                stderr=subprocess.STDOUT,
            )

            server = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            started = time.monotonic()
            last_notice = 0

            while True:

                if server.poll() is not None:
                    raise RuntimeError(
                        ("SERVER_EXIT", name,
                         server.returncode)
                    )

                elapsed = (
                    time.monotonic() - started
                )

                assert elapsed < 1800

                try:

                    models = get_json(
                        "/v1/models"
                    )

                    if MODEL_NAME in {
                        x["id"]
                        for x in models["data"]
                    }:

                        break

                except Exception:
                    pass

                if elapsed - last_notice >= 20:

                    print(
                        name,
                        "startup_s=", round(elapsed, 1),
                        "gpu=", gpu_state(),
                        flush=True,
                    )

                    last_notice = elapsed

                time.sleep(2)

            startup_seconds = (
                time.monotonic() - started
            )

            idle_after_start = gpu_state()

            print(
                "SERVER_READY",
                name,
                startup_seconds,
                idle_after_start,
                flush=True,
            )

            # Validate startup before timed workloads.

            audit_server(log, arm)

            for workload, c, count, tokens in CONFIGS:

                print(
                    "WARMUP",
                    name,
                    workload,
                    "C=", c,
                    flush=True,
                )

                run_wave(
                    workload, c, -1, tokens
                )

                warmup_count += c

                time.sleep(1)

                for wave in range(count):

                    result = run_wave(
                        workload,
                        c,
                        wave,
                        tokens,
                    )

                    result["round"] = round_id
                    result["arm"] = arm

                    waves.append(result)

                    with raw.open("a") as f:

                        f.write(
                            json.dumps(
                                result,
                                ensure_ascii=False,
                            ) + "\n"
                        )

                    requests = result[
                        "requests"
                    ]

                    print(
                        "WAVE_PASS",
                        name,
                        workload,
                        f"C={c}",
                        f"wave={wave}",
                        "TTFT_P50=",
                        round(
                            statistics.median(
                                x["ttft_ms"]
                                for x in requests
                            ), 3
                        ),

                        "TPOT_P50=",
                        round(
                            statistics.median(
                                x["tpot_ms"]
                                for x in requests
                            ), 3
                        ),

                        "TOK_S=",
                        round(
                            result["output_tok_s"],
                            3,
                        ),

                        flush=True,
                    )

                    time.sleep(0.25)

            # Export metrics outside the measured interval.

            try:

                with opener.open(
                    BASE + "/metrics",
                    timeout=10,
                ) as response:

                    (directory / "metrics.txt").write_bytes(
                        response.read()
                    )

            except Exception as exc:

                print(
                    "OPTIONAL_METRICS_UNAVAILABLE",
                    repr(exc),
                )

            identity = audit_server(
                log, arm
            )

            assert server.poll() is None

            assert monitor.poll() is None, (
                "GPU telemetry exited early"
            )

            count = sum(
                len(w["requests"])
                for w in waves
            )

            assert len(waves) == 13
            assert count == 49
            assert warmup_count == 18

            result = {
                "round": round_id,
                "arm": arm,
                "variant": variant,
                "compiled": compiled,

                "startup_seconds":
                    startup_seconds,

                "gpu_after_start":
                    idle_after_start,

                "measured_requests": count,
                "warmup_requests": warmup_count,

                "raw_sha256": digest(raw),

                "identity": identity,
            }

            save(
                directory / "phase_results.json",
                result,
            )

            print(
                "PHASE_COMPLETE",
                name,
                "requests=", count,
                flush=True,
            )

    except BaseException:

        if log.exists():

            print(
                "\n".join(
                    log.read_text(
                        errors="replace"
                    ).splitlines()[-120:]
                )
            )

        raise

    finally:

        stop_owned(server)

        if monitor is not None:

            monitor.terminate()

            try:
                monitor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()

        wait_idle()
        wait_port()

        print(
            "OWNED_PROCESS_CLEANUP_PASS",
            name,
            flush=True,
        )

    return result


# ============================================================
# 6. Execute forward and reverse blocks
# ============================================================

wait_idle()

phases = []

for round_id, arm in PLAN:

    result = run_phase(
        round_id, arm
    )

    phases.append(result)

    save(
        WORK / "progress.json",
        phases,
    )

assert len(phases) == 10

assert sum(
    r["measured_requests"]
    for r in phases
) == 490

assert sum(
    r["warmup_requests"]
    for r in phases
) == 180


# ============================================================
# 7. Paired request and workload validation
# ============================================================

groups = {}
contracts = {}

for phase in phases:

    arm = phase["arm"]
    round_id = phase["round"]

    directory = (
        WORK / f"R{round_id}_{arm}"
    )

    path = directory / "waves.jsonl"

    assert digest(path) == phase[
        "raw_sha256"
    ]

    waves = [
        json.loads(line)

        for line in path.read_text().splitlines()
        if line.strip()
    ]

    assert len(waves) == 13

    for wave in waves:

        key = (
            arm,
            wave["workload"],
            wave["concurrency"],
        )

        groups.setdefault(
            key, []
        ).append(wave)

        for row in wave["requests"]:

            case = (
                row["workload"],
                row["concurrency"],
                row["wave"],
                row["lane"],
            )

            contract = (
                row["payload_sha256"],
                row["prompt_tokens"],
                row["completion_tokens"],
            )

            if case in contracts:

                assert contracts[
                    case
                ] == contract, (
                    "UNMATCHED_WORKLOAD",
                    case, arm,
                )

            else:

                contracts[case] = contract

assert len(contracts) == 49
assert len(groups) == 25

print("MATCHED_REQUEST_CONTRACT_PASS")


# ============================================================
# 8. Summarize latency and throughput
# ============================================================

def summarize(waves):

    rows = [
        row
        for w in waves
        for row in w["requests"]
    ]

    gaps = [
        gap
        for r in rows
        for gap in r["content_gap_ms"]
    ]

    total_time = sum(
        w["duration_s"]
        for w in waves
    )

    result = {
        "waves": len(waves),
        "requests": len(rows),

        "output_tok_s":
            sum(
                w["output_tokens"]
                for w in waves
            ) / total_time,

        "request_s":
            len(rows) / total_time,

        "content_event_count":
            sum(
                r["content_events"]
                for r in rows
            ),

        "completion_tokens":
            sum(
                r["completion_tokens"]
                for r in rows
            ),
    }

    for name in (
        "ttft_ms",
        "tpot_ms",
        "e2e_ms",
    ):

        values = [
            r[name]
            for r in rows
        ]

        result[name + "_p50"] = (
            percentile(values, 0.50)
        )

        result[name + "_p95"] = (
            percentile(values, 0.95)
        )

    if gaps:

        result["content_gap_ms_p95"] = (
            percentile(gaps, 0.95)
        )

    else:

        result["content_gap_ms_p95"] = None

    return result


summaries = []

for (arm, workload, c), waves in sorted(
    groups.items()
):

    summary = {
        "arm": arm,
        "workload": workload,
        "concurrency": c,

        **summarize(waves),
    }

    summary["per_round"] = {

        str(r): summarize([
            w for w in waves
            if w["round"] == r
        ])

        for r in (1, 2)
    }

    summaries.append(summary)

index = {

    (
        s["arm"],
        s["workload"],
        s["concurrency"],
    ): s

    for s in summaries
}

comparisons = []

PAIRS = (
    ("B0", "B1"),
    ("B1", "B2"),
    ("B2", "B4"),
    ("B3", "B4"),
    ("B0", "B4"),
)

for workload, c, count, tokens in CONFIGS:

    for before, after in PAIRS:

        a = index[
            before, workload, c
        ]

        b = index[
            after, workload, c
        ]

        record = {
            "before": before,
            "after": after,
            "workload": workload,
            "concurrency": c,

            "ttft_speedup":
                a["ttft_ms_p50"]
                / b["ttft_ms_p50"],

            "tpot_speedup":
                a["tpot_ms_p50"]
                / b["tpot_ms_p50"],

            "e2e_speedup":
                a["e2e_ms_p50"]
                / b["e2e_ms_p50"],

            "throughput_speedup":
                b["output_tok_s"]
                / a["output_tok_s"],
        }

        record["per_round"] = {}

        for r in ("1", "2"):

            x = a["per_round"][r]
            y = b["per_round"][r]

            record["per_round"][r] = {
                "tpot_speedup":
                    x["tpot_ms_p50"]
                    / y["tpot_ms_p50"],

                "throughput_speedup":
                    y["output_tok_s"]
                    / x["output_tok_s"],
            }

        comparisons.append(record)

assert len(comparisons) == 25

save(
    WORK / "performance_results.json",
    {
        "status": "COMPLETE_REVIEW_REQUIRED",

        "formal_requests": 490,
        "warmup_requests": 180,

        "phases": phases,
        "summaries": summaries,
        "comparisons": comparisons,

        "limitations": [
            "Closed-loop fixed concurrency wave tests.",
            "Client-visible SSE content timing.",
            "Content gap is not necessarily true token gap.",
            "TPOT is estimated from visible content events and usage.",
            "Small sample sizes for per-workload tail metrics.",
            "Only two reversed service blocks.",
            "No fixed clock or power limit changes.",
            "Graph replay hooks disabled for performance measurement.",
            "Startup caches are reused within each arm across rounds.",
        ],
    },
)

print("\n========== PERFORMANCE TABLE ==========")

print(
    "ARM  LOAD   C"
    "   TTFT_P50   TPOT_P50"
    "   E2E_P50   TOK/S"
)

for s in summaries:

    print(
        f"{s['arm']:4s} "
        f"{s['workload']:6s} "
        f"{s['concurrency']:2d} "

        f"{s['ttft_ms_p50']:10.3f} "
        f"{s['tpot_ms_p50']:10.3f} "
        f"{s['e2e_ms_p50']:10.3f} "
        f"{s['output_tok_s']:9.3f}"
    )

print("\n========== HYBRID VS DYNAMIC ==========")

for r in comparisons:

    if (
        r["before"],
        r["after"],
    ) != ("B2", "B4"):

        continue

    print(
        r["workload"],
        "C=", r["concurrency"],

        "TTFT=", round(
            r["ttft_speedup"], 4
        ),

        "TPOT=", round(
            r["tpot_speedup"], 4
        ),

        "E2E=", round(
            r["e2e_speedup"], 4
        ),

        "Throughput=", round(
            r["throughput_speedup"], 4
        ),

        "Per_round=", r["per_round"],
    )

print("\n========== MEMORY EVIDENCE ==========")

for phase in phases:

    print(
        phase["round"],
        phase["arm"],
    )

    for line in phase["identity"][
        "memory_lines"
    ]:

        print(line)

wait_idle()
wait_port()

print("KERNEL01_09C2_WORKLOAD_PASS")

