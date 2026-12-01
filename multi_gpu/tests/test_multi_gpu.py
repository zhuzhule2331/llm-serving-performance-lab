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


class TestSourceEvidence(unittest.TestCase):
    def test_public_hashes(self):
        with (ROOT / "repro/source_evidence.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertGreaterEqual(len(rows), 15)
        for row in rows:
            public = ROOT / row["public_path"]
            if row["public_sha256"] and public.is_file():
                actual = hashlib.sha256(public.read_bytes()).hexdigest()
                self.assertEqual(actual, row["public_sha256"], row["public_path"])

    def test_missing_source_is_labeled(self):
        text = (ROOT / "repro/source_evidence.csv").read_text()
        self.assertIn("OMITTED_UPSTREAM_FULL_FILE", text)
        self.assertIn("communication", (ROOT / "docs/limitations.md").read_text())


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
