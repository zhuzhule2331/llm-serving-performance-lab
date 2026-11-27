
import ast
import json
import os
import re
import subprocess
import time

from pathlib import Path
from collections import Counter, defaultdict


# Reuse only definitions and provenance from 09C2.
# Do not execute the old ten-phase experiment.

reference_path = (
    Path(__file__).resolve().parent
    / "performance_lab_reference.py"
)

source = reference_path.read_text()

tree = ast.parse(source)

phase_loop = next(
    node for node in tree.body
    if isinstance(node, ast.For)
    and isinstance(node.iter, ast.Name)
    and node.iter.id == "PLAN"
)

phase_setup = next(
    node for node in tree.body
    if isinstance(node, ast.Assign)
    and any(
        isinstance(t, ast.Name)
        and t.id == "phases"
        for t in node.targets
    )
    and node.lineno < phase_loop.lineno
)

prefix = "\n".join(
    source.splitlines()[:phase_setup.lineno - 1]
)

# Contains the original provenance, configuration,
# request generator and service management functions.

exec(
    compile(
        prefix,
        str(reference_path),
        "exec",
    ),
    globals(),
)

# Reuse the original latency summarizer.

summarizer = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "summarize"
)

exec(
    compile(
        ast.Module(
            body=[summarizer],
            type_ignores=[],
        ),
        str(reference_path),
        "exec",
    ),
    globals(),
)

ORIGINAL_HYBRID = HYBRID
ORIGINAL_HYBRID_SHA = HYBRID_SHA

PROVENANCE = read_json(
    WORK / "candidate_provenance.json"
)

VARIANTS = {
    "B2": ("DYNAMIC", True),
    "B4": ("HYBRID", True),
    "B5": ("HYBRID", True),
}

PLAN = [
    (1, a) for a in VARIANTS
] + [
    (2, a) for a in reversed(VARIANTS)
]

def select_runtime(arm):

    global HYBRID
    global HYBRID_SHA

    if arm in PROVENANCE:

        row = PROVENANCE[arm]

        HYBRID = Path(row["path"])

        HYBRID_SHA = digest(
            HYBRID / "mlp_w8_pilot/__init__.py"
        )

        assert HYBRID_SHA == row["plugin_sha256"]

        assert digest(
            HYBRID / "hybrid_adapter.py"
        ) == row["adapter_sha256"]

        assert digest(
            HYBRID / "runtime_policy.json"
        ) == row["policy_sha256"]

    else:

        HYBRID = ORIGINAL_HYBRID
        HYBRID_SHA = ORIGINAL_HYBRID_SHA


save(
    WORK / "ablation_configuration.json",
    {
        "plan": PLAN,
        "variants": VARIANTS,
        "common_command": common,
        "workloads": CONFIGS,
        "provenance": PROVENANCE,
        "original_hybrid_sha": ORIGINAL_HYBRID_SHA,
        "dynamic_sha": QUIET_SHA,
    },
)

# ============================================================
# 3. Candidate graph preflight.
#
# These diagnostic runs are separate from performance runs.
# ============================================================

def probe_graph(arm):

    select_runtime(arm)

    wait_idle()
    wait_port()

    directory = WORK / f"probe_{arm}"

    if directory.exists():

        report = directory / "proof.json"

        if report.is_file():

            r = read_json(report)

            assert r["plugin_sha256"] == HYBRID_SHA

            assert r["server_log_sha256"] == digest(
                directory / "server.log"
            )

            print("PROBE_REUSE_PASS", arm)
            return r

        directory.rename(
            WORK / (
                f"probe_{arm}_incomplete_"
                + str(time.time_ns())
            )
        )

    directory.mkdir()

    env, cwd = make_env(
        arm, directory
    )

    env["MLP_W8_HYBRID_GRAPH_AUDIT"] = "1"

    command = make_command(True)

    log = directory / "server.log"

    server = None

    offsets = {}

    evidence = None

    try:

        with log.open("w") as f:

            server = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            start = time.monotonic()
            last_notice = 0

            while True:

                assert server.poll() is None, (
                    arm, "server exited"
                )

                elapsed = (
                    time.monotonic() - start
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
                        "PROBE_STARTUP",
                        arm,
                        round(elapsed, 1),
                        gpu_state(),
                        flush=True,
                    )

                    last_notice = elapsed

                time.sleep(2)

            print("PROBE_READY", arm)

            for c in (1, 4):

                before = log.stat().st_size

                result = run_wave(
                    "TEXT", c, -2, 48
                )

                offsets[c] = (
                    before,
                    log.stat().st_size,
                )

                print(
                    "PROBE_REQUESTS_PASS",
                    arm,
                    c,
                    len(result["requests"]),
                )

            text = log.read_text(
                errors="replace"
            )

            pids = {
                int(p)
                for p in re.findall(
                    r"EngineCore pid=(\d+)",
                    text,
                )
            }

            assert len(pids) == 1

            pid = next(iter(pids))

            for tag in (
                "HYBRID-BOOT",
                "HYBRID-REGISTER",
            ):

                assert (
                    f"[{tag}] pid={pid} "
                    f"sha256={HYBRID_SHA} "
                    f"path={HYBRID}/mlp_w8_pilot/__init__.py"
                ) in text

            assert (
                "Using V2 Model Runner"
                not in text
            )

            def graph_ids(event, value):

                return [
                    int(g)
                    for g in re.findall(
                        rf"\[HYBRID-GRAPH\] pid={pid} "
                        rf"{event} graph=(\d+)",
                        value,
                    )
                ]

            begins = graph_ids(
                "BEGIN", text
            )

            ends = graph_ids(
                "END", text
            )

            assert begins
            assert Counter(begins) == Counter(ends)

            completed = set(ends)

            weights = {}

            for layer, projection, ptr, size in (
                re.findall(
                    rf"\[HYBRID-GRAPH\] pid={pid} "
                    r"WEIGHT layer=(\d+) "
                    r"projection=(\w+) "
                    r"q=(\d+) bytes=(\d+) meta=1",
                    text,
                )
            ):

                key = (
                    int(layer), projection
                )

                assert key not in weights

                weights[key] = (
                    int(ptr), int(size)
                )

            assert set(weights) == {
                (i, p)
                for i in range(36)
                for p in (
                    "gate_up_proj",
                    "down_proj",
                )
            }

            assert sum(
                size for ptr, size
                in weights.values()
            ) == 5439946752

            assert len({
                ptr for ptr, size
                in weights.values()
            }) == 72

            gate_map = {
                weights[i, "gate_up_proj"][0]: i
                for i in range(36)
            }

            captures = defaultdict(list)

            coverage = defaultdict(set)

            for g, m, method, wg, wd in (
                re.findall(
                    rf"\[HYBRID-GRAPH\] pid={pid} "
                    r"MLP graph=(\d+) "
                    r"m=(\d+) method=(\w+) "
                    r"wg=(\d+) wd=(\d+)",
                    text,
                )
            ):

                g, m, wg, wd = map(
                    int, (g, m, wg, wd)
                )

                assert g in completed

                layer = gate_map[wg]

                assert wd == weights[
                    layer, "down_proj"
                ][0]

                if arm == "B5":

                    assert method == (
                        "A16_V7"
                        if m == 1
                        else "A8_TT"
                    )

                else:

                    # No M>1 call may enter the
                    # opaque Hybrid MLP in B6.

                    assert m == 1
                    assert method == "A16_V7"

                captures[g].append(
                    (layer, m, method)
                )

                coverage[m, method].add(
                    layer
                )

            assert coverage[
                1, "A16_V7"
            ] == set(range(36))

            if arm == "B5":

                for m in (2, 4, 8):

                    assert coverage[
                        m, "A8_TT"
                    ] == set(range(36))

            log_bytes = log.read_bytes()

            replay_summary = {}

            for c, (start, end) in (
                offsets.items()
            ):

                segment = log_bytes[
                    start:end
                ].decode(errors="replace")

                replay = graph_ids(
                    "REPLAY", segment
                )

                assert replay

                assert set(replay) <= completed

                actual = defaultdict(set)

                for g in replay:

                    for layer, m, method in (
                        captures.get(g, [])
                    ):

                        actual[m, method].add(
                            layer
                        )

                if c == 1:

                    assert actual[
                        1, "A16_V7"
                    ] == set(range(36))

                if c == 4 and arm == "B5":

                    batched = set()

                    for (m, method), layers in (
                        actual.items()
                    ):

                        if m > 1 and method == "A8_TT":

                            batched.update(layers)

                    assert batched == set(range(36))

                replay_summary[str(c)] = {
                    "replays": len(replay),
                    "coverage": {
                        f"M={m}:{method}":
                            len(layers)
                        for (m, method), layers
                        in actual.items()
                    },
                }

            evidence = {
                "arm": arm,
                "plugin_sha256": HYBRID_SHA,
                "completed_graphs": len(completed),
                "resident_projections": 72,

                "capture_coverage": {
                    f"M={m}:{method}":
                        len(layers)
                    for (m, method), layers
                    in coverage.items()
                },

                "replays": replay_summary,
            }

    except BaseException:

        if log.exists():

            print(
                "\n".join(
                    log.read_text(
                        errors="replace"
                    ).splitlines()[-100:]
                )
            )

        raise

    finally:

        stop_owned(server)

        wait_idle()
        wait_port()

    evidence["server_log_sha256"] = digest(log)

    save(
        directory / "proof.json",
        evidence,
    )

    print(
        "GRAPH_PREFLIGHT_PASS",
        arm,
        json.dumps(evidence),
        flush=True,
    )

    return evidence


proofs = {}

for arm in ("B5",):

    proofs[arm] = probe_graph(arm)


# ============================================================
# 4. Matched performance experiment.
#
# Graph audit is disabled by the original make_env().
# ============================================================

phases = []

for round_id, arm in PLAN:

    select_runtime(arm)

    wait_idle()
    wait_port()

    result = run_phase(
        round_id, arm
    )

    # Also recheck resumed phases.
    directory = (
        WORK / f"R{round_id}_{arm}"
    )

    launch = read_json(
        directory / "launch.json"
    )

    assert launch["command"] == (
        make_command(True)
    )

    identity = audit_server(
        directory / "server.log",
        arm,
    )

    assert identity == result["identity"]

    phases.append(result)

    save(
        WORK / "progress.json",
        phases,
    )

assert len(phases) == 6

assert sum(
    p["measured_requests"]
    for p in phases
) == 294

assert sum(
    p["warmup_requests"]
    for p in phases
) == 108


# ============================================================
# 5. Raw request contract and paired performance statistics.
# ============================================================

groups = defaultdict(list)

contracts = {}

for phase in phases:

    arm = phase["arm"]
    round_id = phase["round"]

    directory = (
        WORK / f"R{round_id}_{arm}"
    )

    path = directory / "waves.jsonl"

    assert digest(path) == phase["raw_sha256"]

    waves = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    assert len(waves) == 13

    keys = set()

    for wave in waves:

        assert wave["round"] == round_id
        assert wave["arm"] == arm

        group = (
            arm,
            wave["workload"],
            wave["concurrency"],
        )

        groups[group].append(wave)

        for row in wave["requests"]:

            key = (
                row["workload"],
                row["concurrency"],
                row["wave"],
                row["lane"],
            )

            assert key not in keys

            keys.add(key)

            assert row["finish_reason"] == "length"

            expected = (
                48
                if row["workload"] == "TEXT"
                else 32
            )

            assert row["completion_tokens"] == expected

            contract = (
                row["payload_sha256"],
                row["prompt_tokens"],
                row["completion_tokens"],
            )

            if key in contracts:

                assert contracts[key] == contract

            else:

                contracts[key] = contract

    assert len(keys) == 49

assert len(contracts) == 49
assert len(groups) == 15

print("MATCHED_ABLATION_REQUESTS_PASS")

summaries = {}

print("\n========== ABLATION PERFORMANCE ==========")

print(
    "ARM LOAD C TTFT_P50 TPOT_P50 "
    "E2E_P50 TOK/S"
)

for key, waves in sorted(
    groups.items()
):

    arm, workload, c = key

    r = {
        "arm": arm,
        "workload": workload,
        "concurrency": c,

        **summarize(waves),

        "per_round": {
            str(i): summarize([
                w for w in waves
                if w["round"] == i
            ])
            for i in (1, 2)
        },
    }

    summaries[key] = r

    print(
        arm,
        workload,
        c,

        f"{r['ttft_ms_p50']:.3f}",
        f"{r['tpot_ms_p50']:.3f}",
        f"{r['e2e_ms_p50']:.3f}",
        f"{r['output_tok_s']:.3f}",
    )

comparisons = []

print("\n========== ABLATION COMPARISONS ==========")

for before, after in (
    ("B2", "B4"),
    ("B4", "B5"),
    ("B2", "B5"),
):

    for workload, c, _, _ in CONFIGS:

        a = summaries[
            before, workload, c
        ]

        b = summaries[
            after, workload, c
        ]

        def ratios(a, b):

            return {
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

        record = {
            "before": before,
            "after": after,
            "workload": workload,
            "concurrency": c,

            **ratios(a, b),

            "per_round": {
                i: ratios(
                    a["per_round"][i],
                    b["per_round"][i],
                )
                for i in ("1", "2")
            },
        }

        comparisons.append(record)

        print(
            f"{before}->{after}",
            workload,
            f"C={c}",
            "TTFT=",
            round(record["ttft_speedup"], 4),
            "TPOT=",
            round(record["tpot_speedup"], 4),
            "TOK/S=",
            round(record["throughput_speedup"], 4),

            "ROUND_TOK/S=",
            [
                round(
                    r["throughput_speedup"], 4
                )
                for r in record[
                    "per_round"
                ].values()
            ],
        )

assert len(comparisons) == 15

save(
    WORK / "ablation_results.json",
    {
        "status": "COMPLETE_REVIEW_REQUIRED",
        "formal_requests": 294,
        "warmup_requests": 108,
        "graph_preflights": proofs,
        "phases": phases,
        "summaries": list(summaries.values()),
        "comparisons": comparisons,
        "provenance": PROVENANCE,
        "limitations": [
            "B6 excluded: full V7 capture evidence failed.",
            "Candidate quality requires separate validation.",
            "SSE TPOT is an estimate.",
            "Concurrent requests do not guarantee fixed physical M.",
            "Two reversed service blocks.",
            "No GPU clock or power changes.",
        ],
    },
)

wait_idle()
wait_port()

print("KERNEL01_09C3_WORKLOAD_PASS")

