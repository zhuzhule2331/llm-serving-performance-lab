import ast
import os
import json
import time
import hashlib
import statistics

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict


ROOT = Path(os.environ["PERF_ROOT"])
WORK = Path(os.environ["HARDWARE_ROOT"])

PREV = Path(
    os.environ["PREVIOUS_HARDWARE_ROOT"]
)

def digest(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


# ============================================================
# 1. Preserve and reuse validated historical analysis functions.
# ============================================================

source_path = PREV / "hardware_analysis.py"

assert digest(source_path) == (
    "2115247b83e7f0937db40e4007e8f9b997"
    "560116168ae8d70ae083fc70d2a845"
)

old_report = PREV / "hardware_analysis.json"

assert digest(old_report) == (
    "1cc9192f1a111c3f7846c17110920e2f2"
    "a3b029a4aed9544b80c3479f75507b9"
)

source = source_path.read_text()

tree = ast.parse(source)

# Execute only the original definitions.
# Do not rerun the old failed alignment loop.

boundary = next(
    n for n in tree.body

    if isinstance(n, ast.Assign)
    and any(
        isinstance(t, ast.Name)
        and t.id == "results"
        for t in n.targets
    )
)

prefix = "\n".join(
    source.splitlines()[:boundary.lineno - 1]
)

exec(
    compile(
        prefix,
        str(source_path),
        "exec",
    ),
    globals(),
)

CURRENT_OFFSET = (
    time.time() - time.perf_counter()
)

print("\n========== CLOCK DIAGNOSTICS ==========")

print("Local time:", datetime.now().isoformat())
print("UTC time:", datetime.now(timezone.utc).isoformat())

print("TZ:", os.getenv("TZ"))
print("tzname:", time.tzname)

print("Wall time:", time.time())
print("Monotonic:", time.monotonic())
print("Perf counter:", time.perf_counter())
print("Current offset:", CURRENT_OFFSET)

print(
    "Perf counter clock:",
    time.get_clock_info("perf_counter"),
)


def iso(t):
    return datetime.fromtimestamp(
        t, timezone.utc
    ).isoformat()


# ============================================================
# 2. Read file timestamps and reconstruct independent anchors.
# ============================================================

def inspect_phase(
    exp, directory, phase
):

    arm = phase["arm"]
    round_id = phase["round"]

    folder = directory / f"R{round_id}_{arm}"

    raw = folder / "waves.jsonl"

    tele = folder / "gpu_telemetry.csv"

    launch = folder / "launch.json"

    phase_file = folder / "phase_results.json"

    assert digest(raw) == phase["raw_sha256"]

    waves = read_jsonl(raw)

    assert len(waves) == 13

    samples = read_telemetry(tele)

    raw_mtime = raw.stat().st_mtime

    tele_mtime = tele.stat().st_mtime

    launch_mtime = launch.stat().st_mtime

    summary_mtime = phase_file.stat().st_mtime

    last_request_end = max(
        row["ended"]
        for wave in waves
        for row in wave["requests"]
    )

    first_request_start = min(
        row["started"]
        for wave in waves
        for row in wave["requests"]
    )

    # The original controller appends the final wave
    # immediately after its requests finish.
    #
    # File mtime is therefore an approximate upper
    # time anchor, not an exact request timestamp.

    phase_offset = (
        raw_mtime - last_request_end
    )

    offset_difference = (
        phase_offset - CURRENT_OFFSET
    )

    tele_first = samples[0]["timestamp"]

    tele_last = samples[-1]["timestamp"]

    # Compare the last telemetry record against
    # the actual file write time.
    #
    # Allow timezone corrections in 15-minute steps,
    # but do not select a correction merely because
    # it maximizes measured-wave coverage.

    candidates = []

    for quarter in range(-56, 57):

        shift = quarter * 900

        error = abs(
            tele_last + shift - tele_mtime
        )

        if error <= 5.0:

            candidates.append({
                "shift_seconds": shift,
                "anchor_error_seconds": error,
            })

    telemetry_shift = (
        candidates[0]["shift_seconds"]
        if len(candidates) == 1
        else None
    )

    # Additional phase provenance checks.
    #
    # Reject implausible ordering and large gaps,
    # rather than silently trusting file timestamps.

    file_order_pass = (
        launch_mtime < raw_mtime
        <= summary_mtime
        <= tele_mtime + 5.0
    )

    summary_delay = (
        summary_mtime - raw_mtime
    )

    summary_delay_pass = (
        0 <= summary_delay <= 60
    )

    startup_seconds = phase["startup_seconds"]

    first_estimated_wall = (
        first_request_start + phase_offset
    )

    startup_anchor_pass = (
        first_estimated_wall
        >= launch_mtime + startup_seconds - 5
    )

    time_evidence_pass = (
        len(candidates) == 1
        and file_order_pass
        and summary_delay_pass
        and startup_anchor_pass
    )

    info = {
        "experiment": exp,
        "arm": arm,
        "round": round_id,

        "telemetry_file": str(tele),
        "telemetry_sha256": digest(tele),

        "raw_mtime_utc": iso(raw_mtime),
        "telemetry_mtime_utc": iso(tele_mtime),

        "telemetry_first_as_local": iso(tele_first),
        "telemetry_last_as_local": iso(tele_last),

        "phase_offset": phase_offset,
        "current_offset": CURRENT_OFFSET,

        "offset_difference_seconds":
            offset_difference,

        "telemetry_shift_candidates":
            candidates,

        "telemetry_shift_seconds":
            telemetry_shift,

        "summary_delay_seconds":
            summary_delay,

        "file_order_pass":
            file_order_pass,

        "summary_delay_pass":
            summary_delay_pass,

        "startup_anchor_pass":
            startup_anchor_pass,

        "time_evidence_pass":
            time_evidence_pass,
    }

    print(
        "TIME_ANCHOR",
        exp, arm, round_id,
        json.dumps(info),
        flush=True,
    )

    total = summarize(samples)

    # Descriptive statistics over samples with
    # at least 50% reported GPU utilization.
    #
    # These may include loading and startup work.

    active_samples = [
        row for row in samples
        if row["gpu_util"] is not None
        and row["gpu_util"] >= 50
    ]

    active = summarize(active_samples)

    return {
        "info": info,
        "waves": waves,
        "samples": samples,
        "total": total,
        "active": active,
    }


phase_data = []

for exp, directory, filename, sha, expected in EXPERIMENTS:

    report_path = directory / filename

    assert digest(report_path) == sha

    report = json.loads(
        report_path.read_text()
    )

    assert len(report["phases"]) == expected

    for phase in report["phases"]:

        phase_data.append(
            inspect_phase(
                exp, directory, phase
            )
        )

assert len(phase_data) == 16


# ============================================================
# 3. Check consistency of reconstructed clock offsets.
# ============================================================

offsets = [
    p["info"]["phase_offset"]

    for p in phase_data
    if p["info"]["time_evidence_pass"]
]

print("\n========== HISTORICAL OFFSET DISTRIBUTION ==========")

if offsets:

    median_offset = statistics.median(offsets)

    print("Median offset:", median_offset)
    print("Minimum offset:", min(offsets))
    print("Maximum offset:", max(offsets))

    print(
        "Offset spread seconds:",
        max(offsets) - min(offsets),
    )

    print(
        "Difference from current offset:",
        median_offset - CURRENT_OFFSET,
    )

else:

    median_offset = None

    print("NO_TRUSTED_HISTORICAL_ANCHORS")


# ============================================================
# 4. Reconstruct approximate measured-wave telemetry.
# ============================================================

phase_results = []
groups = defaultdict(list)

total_waves = 0
aligned_waves = 0
sampled_waves = 0

for item in phase_data:

    info = item["info"]

    waves = item["waves"]

    samples = item["samples"]

    exp = info["experiment"]
    arm = info["arm"]
    round_id = info["round"]

    shift = info["telemetry_shift_seconds"]

    offset = info["phase_offset"]

    accepted = info["time_evidence_pass"]

    phase_samples = []
    wave_results = []

    for wave in waves:

        total_waves += 1

        start = min(
            r["started"]
            for r in wave["requests"]
        ) + offset

        end = max(
            r["ended"]
            for r in wave["requests"]
        ) + offset

        aligned = False
        selected = []

        if accepted:

            first = samples[0]["timestamp"] + shift
            last = samples[-1]["timestamp"] + shift

            aligned = (
                first <= start <= end <= last
            )

            if aligned:

                aligned_waves += 1

                selected = [
                    row for row in samples

                    if start
                    <= row["timestamp"] + shift
                    <= end
                ]

        if selected:

            sampled_waves += 1

        phase_samples.extend(selected)

        groups[
            exp,
            arm,
            wave["workload"],
            wave["concurrency"],
        ].extend(selected)

        wave_results.append({
            "workload": wave["workload"],
            "concurrency": wave["concurrency"],
            "wave": wave["wave"],

            "approximately_aligned":
                aligned,

            "telemetry":
                summarize(selected),
        })

    phase_results.append({
        "time_anchor": info,

        "whole_phase":
            item["total"],

        "whole_phase_util_ge_50":
            item["active"],

        "approximately_measured":
            summarize(phase_samples),

        "waves": wave_results,
    })


def fmt(x):
    return "N/A" if x is None else f"{x:.2f}"


def display(label, s):

    if not s["samples"]:

        return label + " NO_SAMPLES"

    cap = s["power_cap_active_fraction"]

    return (
        label

        + f" N={s['samples']}"

        + " SM_MED="
        + fmt(s["sm_mhz"]["median"])

        + " MEM_MED="
        + fmt(s["memory_mhz"]["median"])

        + " POWER_MED="
        + fmt(s["power_w"]["median"])

        + " POWER_MAX="
        + fmt(s["power_w"]["max"])

        + " TEMP_MED="
        + fmt(s["temperature_c"]["median"])

        + " CAP_ACTIVE_PCT="
        + fmt(None if cap is None else cap * 100)
    )


# ============================================================
# 5. Whole-phase results remain useful even without alignment.
# ============================================================

print("\n========== WHOLE PHASE TELEMETRY ==========")

for p in phase_results:

    info = p["time_anchor"]

    label = (
        f"{info['experiment']} "
        f"{info['arm']} "
        f"R{info['round']}"
    )

    print(
        display(label, p["whole_phase"])
    )


print("\n========== GPU UTILIZATION >= 50% ==========")

for p in phase_results:

    info = p["time_anchor"]

    label = (
        f"{info['experiment']} "
        f"{info['arm']} "
        f"R{info['round']}"
    )

    s = p["whole_phase_util_ge_50"]

    print(display(label, s))

    print(
        "CLOCK_HISTOGRAM",
        s.get("sm_clock_histogram"),
    )

    print(
        "POWER_CAP_HISTOGRAM",
        s.get("power_cap_histogram"),
    )


# ============================================================
# 6. Approximate workload-level comparison.
# ============================================================

print("\n========== APPROXIMATE WORKLOAD TELEMETRY ==========")

workload_results = []

for key, samples in sorted(groups.items()):

    exp, arm, workload, c = key

    s = summarize(samples)

    workload_results.append({
        "experiment": exp,
        "arm": arm,
        "workload": workload,
        "concurrency": c,
        **s,
    })

    print(
        display(
            f"{exp} {arm} {workload} C={c}",
            s,
        )
    )


# ============================================================
# 7. Final coverage report
# ============================================================

assert total_waves == 208

anchor_count = sum(
    p["time_anchor"]["time_evidence_pass"]
    for p in phase_results
)

shift_distribution = Counter(
    p["time_anchor"]["telemetry_shift_seconds"]

    for p in phase_results
    if p["time_anchor"]["time_evidence_pass"]
)

print("\n========== FINAL COVERAGE ==========")

print("Service phases:", len(phase_results))
print("Trusted approximate anchors:", anchor_count)
print("Telemetry shift distribution:", shift_distribution)

print("Measured waves:", total_waves)
print("Approximately aligned waves:", aligned_waves)
print("Sampled waves:", sampled_waves)

coverage = sampled_waves / total_waves

print(
    "Sample coverage percent:",
    round(coverage * 100, 3),
)

result = {
    "status": "COMPLETE_REVIEW_REQUIRED",

    "current_offset": CURRENT_OFFSET,

    "historical_offset_median":
        median_offset,

    "phase_results":
        phase_results,

    "workload_results":
        workload_results,

    "coverage": {
        "phases": len(phase_results),
        "accepted_anchors": anchor_count,
        "total_waves": total_waves,
        "aligned_waves": aligned_waves,
        "sampled_waves": sampled_waves,
        "fraction": coverage,
    },

    "limitations": [
        "Historical file mtime is an approximate time anchor.",
        "File timestamps may have been altered after recording.",
        "The original controller did not save a clock bridge.",
        "Whole-phase statistics include startup and shutdown.",
        "High-utilization samples may include non-inference work.",
        "Telemetry readings may use rolling windows.",
        "No historical per-thread CPU telemetry.",
        "No causal attribution of performance differences.",
    ],
}

(WORK / "hardware_analysis_recovered.json").write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    )
)

if sampled_waves == total_waves:

    print("APPROXIMATE_FULL_COVERAGE")

elif sampled_waves:

    print("APPROXIMATE_PARTIAL_COVERAGE")

else:

    print("WORKLOAD_ALIGNMENT_UNAVAILABLE")
    print("USE_WHOLE_PHASE_STATISTICS_ONLY")

print("HARDWARE_RECOVERY_ANALYSIS_COMPLETE")

