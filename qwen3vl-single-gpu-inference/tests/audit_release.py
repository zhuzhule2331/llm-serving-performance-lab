"""Check a release candidate using the standard library and no runtime imports."""
import argparse
import ast
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tomllib
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SHA = re.compile(r"[0-9a-f]{64}\Z")
PRIVATE_PATTERNS = (
    re.compile(r"(?i)\bGPU-[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}\b"),
    re.compile(r"(?i)(?:/(?:home|root|Users)/[\w.-]+|/mnt/[a-z]/Users/|[A-Z]:\\Users\\)"),
    re.compile(r"(?i)(?<![\w/])(?:sk-|hf_|ghp_|github_pat_|AKIA)[a-z0-9_-]{16,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(?:https?://[^/\s]+:[^/@\s]+@|\bBearer\s+[\w.-]{24,})"),
    re.compile(r"""(?i)\b(?:api[_-]?key|access[_-]?token|password)\s*[:=]\s*['"][^'"]{12,}['"]"""),
)
ALLOWED_SUFFIXES = {".py", ".cu", ".cpp", ".json", ".csv", ".md", ".yml", ".toml",
                    ".png", ".txt", ".sh", ".cff", ".mmd"}
ALLOWED_NAMES = {"LICENSE", "NOTICE", ".gitignore"}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        assert reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), path
        rows = list(reader)
    assert rows and all(None not in row and all(value is not None for value in row.values()) for row in rows), path
    return rows


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12), (a, b)


def inside(path, root):
    assert path.resolve().is_relative_to(root.resolve()), path


def release_paths():
    # Only root-level build/audit/output directories are generated or private.
    # Nested directories named scripts/build or scripts/audit are source.
    root_ignored = {".git", ".venv", "__pycache__", "build", "dist", "models",
                    "datasets", "local_runs", "raw_archive", "audit", "career_materials"}
    nested_ignored = {".git", ".venv", "__pycache__"}
    for parent, dirs, files in os.walk(ROOT):
        folder = Path(parent)
        ignored = root_ignored if folder == ROOT else nested_ignored
        dirs[:] = sorted(d for d in dirs if d not in ignored)
        for name in dirs:
            assert not (folder / name).is_symlink(), folder / name
        for name in sorted(files):
            if name.endswith(".local.toml"):
                continue
            yield folder / name


def inventory():
    count = 0
    for path in release_paths():
        assert not path.is_symlink(), path
        relative = path.relative_to(ROOT)
        assert path.is_file(), path
        assert (path.suffix in ALLOWED_SUFFIXES or path.name in ALLOWED_NAMES), path
        assert path.stat().st_size <= 2*1024**2, path
        if path.suffix == ".png":
            assert relative.parts[:2] in {("repro", "figures"), ("assets", "figures")}, path
            assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), path
            count += 1
            continue
        body = path.read_text(encoding="utf-8")
        if path != Path(__file__).resolve():
            for pattern in PRIVATE_PATTERNS:
                assert not pattern.search(body), (relative, pattern.pattern)
        if path.suffix == ".py":
            compile(ast.parse(body, filename=str(relative)), str(relative), "exec")
        elif path.suffix == ".json":
            load_json(path)
        elif path.suffix == ".toml":
            tomllib.loads(body)
        elif path.suffix == ".csv":
            read_csv(path)
        elif path.suffix == ".sh":
            # A shell script is text; a syntax check is intentionally left to
            # shellcheck/CI because the audit must stay standard-library-only.
            assert body.strip(), relative
        elif path.suffix == ".md":
            for target in re.findall(r"\]\(([^)]+)\)", body):
                link = urlsplit(target)
                if not link.scheme and link.path:
                    local = path.parent / unquote(link.path)
                    inside(local, ROOT)
                    assert local.exists(), (path, target)
        count += 1
    print(f"PASS repository text, syntax, links, size and sensitive-pattern scan ({count} files)")


def provenance(raw_archive):
    sources = load_json(RESULTS / "source_manifest.json")
    evidence = load_json(RESULTS / "evidence_manifest.json")
    for name, row in sources.items():
        path = ROOT / name
        inside(path, ROOT)
        assert digest(path) == row["candidate_sha256"], path
        assert row["redacted"] == (row["archive_sha256"] != row["candidate_sha256"]), path
        origin = row["archive_path"]
        assert origin.startswith("source_tree/") and SHA.fullmatch(row["archive_sha256"]), origin
        if raw_archive is not None:
            inside(raw_archive / origin, raw_archive)
            assert digest(raw_archive / origin) == row["archive_sha256"], origin
    for name, sha in evidence.items():
        assert name.startswith("source_tree/") and SHA.fullmatch(sha), name
        if raw_archive is not None:
            inside(raw_archive / name, raw_archive)
            assert digest(raw_archive / name) == sha, name
    ids = []
    for row in read_csv(RESULTS / "claims_evidence.csv"):
        ids.append(row["claim_id"])
        listed = list(zip(row["original_paths"].split("|"), row["original_sha256"].split("|"), strict=True))
        assert listed and all(evidence.get(name) == sha for name, sha in listed), row["experiment"]
    assert len(ids) == len(set(ids)) == 16, ids
    for table in RESULTS.rglob("*.csv"):
        for row in read_csv(table):
            for key in ("source","source_a","source_b","profile_source"):
                if key in row:
                    assert row[key] in evidence, (table, row[key])
    print(f"PASS source hashes and evidence references ({len(sources)} snapshots, {len(evidence)} evidence files)")
    print("PASS private archive evidence hashes" if raw_archive is not None else "SKIP private archive evidence hashes")


def lm_head(raw_archive):
    """Verify the sanitized LM Head evidence without importing CUDA."""
    manifest = load_json(RESULTS / "lm_head/source_manifest.json")
    for name, row in manifest["files"].items():
        path = ROOT / name
        inside(path, ROOT)
        assert digest(path) == row["candidate_sha256"], path
        if raw_archive is not None and row["archive_path"] and row["archive_sha256"]:
            original = raw_archive / row["archive_path"]
            inside(original, raw_archive)
            assert digest(original) == row["archive_sha256"], row["archive_path"]
    summary = load_json(RESULTS / "lm_head/final_bench_results.summary.json")
    assert summary["scope"].startswith("single LM Head")
    close(summary["bf16_div_vec4"], 2.1590243101468936)
    close(summary["v2_div_vec4"], 1.4034936061052625)
    metrics = load_json(RESULTS / "lm_head/ncu_key_metrics.json")
    v2 = metrics["v2"]["sass__inst_executed_global_loads"]["value"]
    vec4 = metrics["vec4"]["sass__inst_executed_global_loads"]["value"]
    close(1 - vec4/v2, 0.7470817120622568)
    print("PASS LM Head source hashes, latency ratios and NCU instruction arithmetic")


def serving():
    phases = defaultdict(list)
    for row in read_csv(RESULTS / "serving/closed_loop_phases.csv"):
        phases[tuple(row[key] for key in ("experiment","arm","workload","concurrency"))].append(row)
    for row in read_csv(RESULTS / "serving/closed_loop.csv"):
        items = phases.pop(tuple(row[key] for key in ("experiment","arm","workload","concurrency")))
        output = sum(int(x["output_tokens_total"]) for x in items)
        duration = sum(float(x["total_wave_seconds"]) for x in items)
        close(output/duration,row["output_tok_s"])
        close(sum(int(x["requests"]) for x in items),row["requests"])
    assert not phases
    fixed = read_csv(RESULTS / "serving/final_fixed_concurrency.csv")
    assert sum(int(r["requests"]) for r in fixed) == 588
    raw = defaultdict(list)
    for row in read_csv(RESULTS / "serving/open_loop_inputs.csv"):
        raw[(row["job"],row["rate"])].append(row)
    counts = 0
    for row in read_csv(RESULTS / "serving/open_loop.csv"):
        items = raw.pop((row["job"],row["rate"]))
        assert sorted(int(x["id"]) for x in items) == list(range(20*int(row["rate"])))
        good = sum(int(x["slo"]) for x in items)
        within = sum(int(x["slo"]) and float(x["completed_offset_s"])<=20 for x in items)
        close(good,row["good"])
        close(good/len(items),row["slo_fraction"])
        close(within/20,row["window_goodput"])
        close(good/max(20,max(float(x["completed_offset_s"]) for x in items)),row["cohort_goodput"])
        counts += len(items)
    assert not raw and counts == 1920
    ledgers = load_json(RESULTS / "serving/run_ledgers.json")
    assert ledgers["kernel01_final_auto_v1"]["statuses"] == {"PASS":24}
    assert ledgers["kernel01_final_auto_unlocked"]["statuses"]["PASS"] == 11
    for row in read_csv(RESULTS / "kernel/shape_dispatch.csv"):
        close(float(row["bf16_us"])/float(row["candidate_us"]),row["speedup"])
    print("PASS serving, pressure, run ledgers and kernel timing arithmetic")


def quality():
    # Per-case ChartQA booleans are excluded from the public candidate because
    # the dataset terms are not resolved. Aggregate score tables remain.
    if not (RESULTS / "quality/paired_inputs.csv").is_file():
        scores = read_csv(RESULTS / "quality/arm_scores.csv")
        assert len(scores) == 10
        assert all(int(row["predictions"]) == 64 for row in scores)
        print("NOT_TESTED per-case ChartQA inputs excluded; aggregate quality scores present")
        return
    rows = defaultdict(dict)
    for item in read_csv(RESULTS / "quality/paired_inputs.csv"):
        group = rows[item["experiment"], item["arm"]]
        assert item["ordinal"] not in group
        group[item["ordinal"]] = item
    counts = defaultdict(int)
    for record in read_csv(RESULTS / "quality/arm_scores.csv"):
        group = rows[record["experiment"], record["arm"]]
        assert len(group) == int(record["predictions"]) == 64
        counts[record["experiment"]] += len(group)
        for metric in ("exact","relaxed"):
            close(sum(int(item[metric]) for item in group.values()),record[metric])
    assert counts == {"09C1":256,"Final Auto v1 09Q":384}
    for pair in read_csv(RESULTS / "quality/paired.csv"):
        a,b = (rows[pair["experiment"],pair[key]] for key in ("baseline","candidate"))
        metric = pair["metric"]
        assert a.keys() == b.keys()
        lost = sum(a[i][metric]=="1" and b[i][metric]=="0" for i in a)
        gained = sum(a[i][metric]=="0" and b[i][metric]=="1" for i in a)
        close(lost,pair["lost"])
        close(gained,pair["gained"])
        close(gained-lost,pair["net"])
        n = lost+gained
        close(min(1,2*sum(math.comb(n,i) for i in range(min(lost,gained)+1))/2**n),pair["p_exact_mcnemar"])
    print("PASS ChartQA counts and paired discordance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-archive", type=Path)
    args = parser.parse_args()
    inventory()
    provenance(args.raw_archive)
    lm_head(args.raw_archive)
    serving()
    quality()
    print("NOT_TESTED CUDA device execution, runtime imports, GPU numerical tests and serving (this audit)")


if __name__ == "__main__":
    main()
