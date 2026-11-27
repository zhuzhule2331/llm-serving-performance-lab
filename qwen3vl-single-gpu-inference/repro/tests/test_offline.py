"""CPU-only contract and isolation tests. No Torch, Triton, vLLM or device access."""
import ast
import ctypes
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from repro.abi import ABI, BACKENDS, TARGETS, filename, source_filename
from repro.build import build, check_symbols, command
from repro.config import REPO, SOURCE, read_settings, validate_model
from repro.plugin import projection_id
from repro.service import GROUP, PLUGIN, VALUE, plugin_metadata, service_command, service_environment, verify_worker


class Offline(unittest.TestCase):
    def setUp(self):
        self.config = read_settings(SOURCE / "config.example.toml")

    def test_config_and_plan(self):
        self.assertEqual(self.config.layers, (0,))
        self.assertEqual(self.config.library, REPO / "build/repro")
        eager = service_command(self.config, "eager")
        self.assertIn("--enforce-eager", eager)
        graph = service_command(self.config, "graph")
        options = json.loads(graph[graph.index("--compilation-config")+1])
        self.assertEqual(options["cudagraph_capture_sizes"], [1, 2, 4, 8])
        self.assertEqual(eager[eager.index("--host")+1], "127.0.0.1")
        self.assertEqual(TARGETS["b2"], ())
        self.assertNotIn("cutlass_int8", BACKENDS["b5"])
        cfg = replace(self.config, cutlass=Path("/opt/include"))
        args = command(cfg, "cutlass_int8", Path("test.so"))
        self.assertEqual(args[args.index("-I")+1], "/opt/include")
        self.assertIn("-arch=sm_86", args)

    def test_library_abi_matches_archived_source(self):
        pattern = re.compile(r'extern "C"\s*(int|void\*?)\s+(\w+)\s*\((.*?)\)\s*\{', re.S)
        for library, expected in ABI.items():
            text = (SOURCE / "cuda" / source_filename(library)).read_text()
            functions = {}
            for ret, name, signature in pattern.findall(text):
                ctypes_return = {"int":ctypes.c_int, "void*":ctypes.c_void_p, "void":None}[ret]
                types = []
                for param in signature.split(","):
                    if "int*" in param:
                        types.append(ctypes.POINTER(ctypes.c_int))
                    elif "void*" in param:
                        types.append(ctypes.c_void_p)
                    else:
                        self.assertRegex(param, r"^\s*int +\w+\s*$")
                        types.append(ctypes.c_int)
                functions[name] = ctypes_return, types
            self.assertEqual(functions, expected, library)

    def test_missing_export_fails(self):
        with patch("repro.build.subprocess.check_output", return_value="0000 T w8_v7_launch"):
            with self.assertRaisesRegex(RuntimeError, "swiglu_launch"):
                check_symbols(Path(filename("w8_v7")), "w8_v7")

    def test_build_dry_run_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "output"
            with patch("repro.build.subprocess.run") as run, patch("builtins.print"):
                build(replace(self.config, library=out), "hybrid", dry_run=True)
                run.assert_not_called()
            self.assertFalse(out.exists())

    def test_model_metadata_index_and_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            text = dict(hidden_size=4096, intermediate_size=12288, num_hidden_layers=36)
            (root/"config.json").write_text(json.dumps(dict(model_type="qwen3_vl",text_config=text)))
            for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
                (root/name).write_text("{}")
            index = root/"model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map":{"a": "part.safetensors"}}))
            with self.assertRaisesRegex(ValueError, "Missing or empty"):
                validate_model(root)
            (root/"part.safetensors").write_bytes(b"test")
            self.assertEqual(validate_model(root), ["part.safetensors"])
            index.write_text(json.dumps({"weight_map":{"a": "../part.safetensors"}}))
            with self.assertRaisesRegex(ValueError, "Invalid safetensors"):
                validate_model(root)

    def test_vllm_entry_point_without_install_or_import(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            plugin_metadata(path)
            env = service_environment(self.config, "b2", path)
            code = f"""
import importlib.metadata as m
import sys
points=list(m.entry_points(group={GROUP!r}, name={PLUGIN!r}))
assert len(points)==1 and points[0].value=={VALUE!r}
assert callable(points[0].load())
assert all(name not in sys.modules for name in ('torch', 'vllm', 'triton'))
"""
            subprocess.run([sys.executable, "-B", "-c", code], env=env, cwd=path, check=True)

    def test_projection_scope(self):
        layers = (0, 3)
        prefix = "language_model.model.layers.3.mlp.gate_up_proj"
        self.assertEqual(projection_id(prefix, layers), (3, "gate_up_proj"))
        self.assertIsNone(projection_id(prefix, (0,)))
        self.assertIsNone(projection_id(prefix.replace("language_model","visual"), layers))

    def test_repro_quant_kernel_has_no_checkpoint_import(self):
        source = (SOURCE/"runtime/b2_kernels.py").read_text()
        tree = ast.parse(source)
        self.assertFalse(any(isinstance(node, ast.Expr) for node in tree.body))
        self.assertNotIn("AutoConfig", source)
        self.assertEqual({node.name for node in tree.body if isinstance(node, ast.FunctionDef)},
                         {"w8_decode","quantize_activations"})

    def test_worker_identity_and_release_coverage(self):
        digest = hashlib.sha256((SOURCE/"plugin.py").read_bytes()).hexdigest()
        marker = "[QWEN3VL-REPRO] pid=123 backend=b2 "
        prefix = "RELEASED language_model.model.layers.0.mlp."
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory)/"engine.log"
            rows = [marker+"REGISTERED sha256="+digest,
                    "(EngineCore pid=123) "+marker+prefix+"gate_up_proj",
                    "(EngineCore pid=456) "+marker+prefix+"down_proj"]
            log.write_text("\n".join(rows))
            with self.assertRaisesRegex(ValueError, "matching registration"):
                verify_worker(self.config, "b2", log)
            log.write_text("\n".join(rows).replace("pid=456","pid=123"))
            with self.assertRaisesRegex(ValueError, "No graph capture marker"):
                verify_worker(self.config, "b2", log, require_graph=True)
            with log.open("a") as stream:
                stream.write("\n(EngineCore pid=123) Graph capturing finished")
            with patch("builtins.print"):
                verify_worker(self.config, "b2", log, require_graph=True)


if __name__ == "__main__":
    unittest.main()
