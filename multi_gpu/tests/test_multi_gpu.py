import csv
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.aggregate import load_matrix, select, summarize  # noqa: E402
from communication.comm_metrics import summarize as comm_summary  # noqa: E402
from data_parallel.cost_router import choose_replica, release, request_cost  # noqa: E402
from data_parallel.r7_router import (  # noqa: E402
    is_kv_cache_aware,
    release_route,
    request_cost as r7_request_cost,
    select_route,
)
from tensor_parallel import check_env  # noqa: E402
from tensor_parallel.shapes import scale_equivalence_note, tp2_shapes  # noqa: E402


class TestShapes(unittest.TestCase):
    def test_tp2_shapes(self):
        s = tp2_shapes()
        self.assertEqual(s.gate_up_local, (12288, 4096))
        self.assertEqual(s.down_local, (4096, 6144))
        self.assertEqual(s.projections_per_rank(), 72)
        self.assertEqual(s.local_weight_elements(), 36 * (12288 * 4096 + 4096 * 6144))
        self.assertIn("not numerically identical", scale_equivalence_note())


class TestCostRouter(unittest.TestCase):
    def test_cost_formula_and_tiebreak(self):
        self.assertEqual(request_cost(0), 1.0)
        self.assertEqual(request_cost(512), 2.0)
        result = choose_replica([1.0, 2.0], [[0.5], [2.0]], [8000, 8001])
        self.assertEqual(result["port"], 8000)
        self.assertEqual(result["semantics"], "DYNAMIC_INFLIGHT_COST_NOT_KV_CACHE_AWARE")

    def test_release(self):
        costs = [1.5]
        release(costs, 1.5)
        self.assertEqual(costs, [])
        with self.assertRaises(ValueError):
            release(costs, 1.5)


class TestRealR7Router(unittest.TestCase):
    def test_actual_tiebreak_and_release(self):
        self.assertEqual(r7_request_cost(0), 1.0)
        active = [0.0, 0.0]
        port = select_route([8000, 8001], active, preferred=8000, weight=2.0, use_costs=True)
        self.assertEqual(port, 8000)
        self.assertEqual(active, [2.0, 0.0])
        release_route([8000, 8001], active, port, 2.0)
        self.assertEqual(active, [0.0, 0.0])

        # The actual R7 tie-break prefers the RR port, unlike the simpler teaching port.
        active = [1.0, 0.5]
        port = select_route([8000, 8001], active, preferred=8000, weight=1.0, use_costs=True)
        self.assertEqual(port, 8001)
        self.assertFalse(is_kv_cache_aware())

    def test_excerpt_is_present(self):
        text = (ROOT / "data_parallel/r7_router_excerpt.py.txt").read_text()
        self.assertIn("VERBATIM EXCERPT", text)
        self.assertIn("def r7_wave", text)
        self.assertIn("active[port]-=weight", text)


class TestCommunicationData(unittest.TestCase):
    def test_h_grade_table(self):
        result = comm_summary(ROOT / "data/communication_mg02.csv")
        self.assertEqual(len(result["rows"]), 4)
        self.assertAlmostEqual(result["rows"][0]["v1_v3_reduction_pct"], 46.4126, places=2)
        self.assertGreater(result["rows"][0]["v3_nccl_ratio"], 1.0)
        self.assertIn("NOT_END_TO_END", result["scope"])


class TestBenchmarkData(unittest.TestCase):
    def test_matrix_and_summary(self):
        rows = load_matrix(ROOT / "data/r7_saturation_matrix.csv")
        self.assertGreater(len(rows), 0)
        self.assertIn("DP2_W8_COST_SAT_G32", {r["task"] for r in rows})
        selected = select(rows, workload="sat_text")
        self.assertTrue(all(r["workload"] == "sat_text" for r in selected))
        summary = summarize(rows)
        self.assertEqual(summary["scope"], "FROZEN_R7_AGGREGATE_ONLY")
        self.assertEqual(summary["requests"], 20480)  # R7 aggregate formal request count

    def test_protocol_has_no_corpus_payload(self):
        data = json.loads((ROOT / "data/protocol.json").read_text())
        self.assertFalse(data["corpus"]["raw_corpus_included"])
        self.assertEqual(data["r7"]["pass"], 11)
        self.assertEqual(data["r7"]["skipped"], 4)
        self.assertEqual(data["r6"]["artifact_checks_passed"], 236)


class TestR6Evidence(unittest.TestCase):
    def test_runtime_facts_and_pure_w8(self):
        facts = json.loads((ROOT / "data/r6_runtime_facts.json").read_text())
        self.assertEqual(
            facts["archive"]["sha256"],
            "b84dc5e41ffa022a19e13f2410340a4855b2a0d5dad7b0e27e755bb23cae6fef",
        )
        self.assertEqual(facts["archive"]["artifact_checks_passed"], 236)
        self.assertEqual(facts["archive"]["artifact_checks_failed"], 0)
        self.assertEqual(facts["tasks"]["pass"], 11)
        self.assertEqual(facts["tasks"]["skipped"], 1)
        self.assertAlmostEqual(facts["pure_w8_g16"]["C8"]["baseline"], 230.19645175918893)
        self.assertAlmostEqual(facts["pure_w8_g16"]["C8"]["candidate"], 302.6170229071746)
        self.assertAlmostEqual(facts["pure_w8_g16"]["C16"]["baseline"], 322.909110606394)
        self.assertAlmostEqual(facts["pure_w8_g16"]["C16"]["candidate"], 393.5454152207491)
        self.assertEqual(facts["pure_w8_g16"]["gate_pass"], 18)
        self.assertEqual(facts["pure_w8_g16"]["gate_total"], 20)
        self.assertEqual(facts["w8"]["quantized_projections_per_rank"], 72)

    def test_pure_gate_rows(self):
        rows = list(csv.DictReader((ROOT / "data/r6_pure_w8_gate.csv").read_text().splitlines()))
        self.assertEqual(len(rows), 20)
        self.assertEqual(sum(r["pass_gate"] == "True" for r in rows), 18)
        failures = {(r["workload"], int(r["concurrency"])) for r in rows if r["pass_gate"] != "True"}
        self.assertEqual(failures, {("image", 16), ("text", 2)})

    def test_exact_text_values(self):
        rows = {r["config"]: r for r in csv.DictReader((ROOT / "data/r6_tp2_text.csv").read_text().splitlines())}
        self.assertAlmostEqual(float(rows["TP2_BF16_G16"]["C8"]), 230.196452, places=6)
        self.assertAlmostEqual(float(rows["TP2_W8_G16"]["C8"]), 302.617023, places=6)
        self.assertAlmostEqual(float(rows["TP2_BF16_G16"]["C16"]), 322.909111, places=6)
        self.assertAlmostEqual(float(rows["TP2_W8_G16"]["C16"]), 393.545415, places=6)

    def test_memory_rows_are_a_grade(self):
        rows = {r["config"]: r for r in csv.DictReader((ROOT / "data/r6_memory_kv.csv").read_text().splitlines())}
        self.assertEqual(rows["TP2_BF16_G16"]["provenance"], "A: R6 server logs")
        self.assertEqual(rows["TP2_W8_G16"]["provenance"], "A: R6 server logs")
        self.assertEqual(rows["TP2_BF16_G16"]["logical_kv_tokens"], "142384")
        self.assertEqual(rows["TP2_W8_G16"]["logical_kv_tokens"], "179232")


class TestSourceEvidence(unittest.TestCase):
    def test_public_hashes(self):
        with (ROOT / "repro/source_evidence.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertGreaterEqual(len(rows), 40)
        for row in rows:
            public = ROOT / row["public_path"]
            if row["public_sha256"]:
                # A recorded public hash is a promise that the public file exists.
                self.assertTrue(public.is_file(), row["public_path"])
                actual = hashlib.sha256(public.read_bytes()).hexdigest()
                self.assertEqual(actual, row["public_sha256"], row["public_path"])

    def test_source_manifest_statuses_and_hashes(self):
        path = ROOT / "communication/source/source_manifest.csv"
        rows = list(csv.DictReader(path.read_text().splitlines()))
        self.assertGreaterEqual(len(rows), 6)
        statuses = {r["status"] for r in rows}
        self.assertIn("SOURCE_RECOVERED_RUNTIME_HASH_UNVERIFIED", statuses)
        self.assertIn("SOURCE_PAYLOAD_VERIFIED_RUNTIME_UNVERIFIED", statuses)
        for row in rows:
            public = ROOT / row["public_path"]
            self.assertTrue(public.is_file(), row["public_path"])
            self.assertEqual(hashlib.sha256(public.read_bytes()).hexdigest(), row["public_sha256"])

    def test_missing_source_is_labeled(self):
        text = (ROOT / "repro/source_evidence.csv").read_text()
        self.assertIn("OMITTED_UPSTREAM_FULL_FILE", text)
        self.assertIn("SOURCE_RECOVERED_RUNTIME_HASH_UNVERIFIED", text)
        self.assertIn("communication/source", (ROOT / "docs/limitations.md").read_text())

    def test_dependency_hashes_and_preflight(self):
        self.assertEqual(check_env.PLUGIN_SHA256, "8efa2e59c52bc681456a730da27b732da4a35644ed6f6ba65a6390cfe6359727")
        self.assertEqual(check_env.EXP015_SHA256, "779c504cc659fb92add667e471a3decbc2d99dd24a49ac7dc6e0e472204d5a7e")
        for relative, expected in (
            ("tensor_parallel/overlay/mlp_w8_pilot/__init__.py", check_env.PLUGIN_SHA256),
            ("tensor_parallel/overlay/mlp_w8_pilot/e5j_generated_kernels.py", check_env.KERNEL_SHA256),
            ("../qwen3vl-single-gpu-inference/quantization/exp015_dual_path.py", check_env.EXP015_SHA256),
            ("../qwen3vl-single-gpu-inference/quantization/exp017_w8a8_prefill.py", check_env.EXP017_SHA256),
        ):
            path = (ROOT / relative).resolve()
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        report = check_env.check(ROOT.parent, {})
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["scope"], "CPU_ONLY_CONFIGURATION_PREFLIGHT_NOT_A_GPU_TEST")


class TestFigures(unittest.TestCase):
    def test_svg_assets_exist(self):
        for name in (
            "fig_tp2_w8_g16.svg", "fig_dp_saturation.svg", "fig_memory_kv.svg",
            "fig_communication.svg", "fig_pp_stage.svg", "fig_tp_dataflow.svg",
            "fig_pp_partition.svg",
        ):
            path = ROOT / "figures" / name
            self.assertTrue(path.is_file(), name)
            self.assertIn("<svg", path.read_text()[:200])


if __name__ == "__main__":
    unittest.main()
