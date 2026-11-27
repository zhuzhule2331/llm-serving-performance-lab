"""Configuration and model filesystem checks. This module uses only the standard library."""
from dataclasses import dataclass
import json
from pathlib import Path
import re
import tomllib

REPO = Path(__file__).resolve().parent.parent
SOURCE = Path(__file__).resolve().parent
GPU_UUID = re.compile(r"GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}\Z")


@dataclass(frozen=True)
class Settings:
    model: Path
    uuid: str
    nvcc: str
    library: Path
    state: Path
    cutlass: Path | None
    port: int
    name: str
    max_len: int
    token_budget: int
    max_seqs: int
    utilization: float
    omp_threads: int
    layers: tuple[int, ...]


def read_settings(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    env, gpu, model, service = (config[name] for name in ("environment", "gpu", "model", "service"))

    def relative(value):
        return (path.parent / Path(value).expanduser()).resolve()

    def positive(key, upper):
        value = service[key]
        if type(value) is not int or not 1 <= value <= upper:
            raise ValueError(f"service.{key} must be in 1..{upper}")
        return value

    layers = service["layers"]
    if layers == "all":
        layers = list(range(36))
    if (not isinstance(layers, list) or not layers
            or any(type(i) is not int or not 0 <= i < 36 for i in layers)
            or len(layers) != len(set(layers))):
        raise ValueError("service.layers must be 'all' or distinct layer IDs in 0..35")
    uuid = gpu["uuid"]
    if uuid != "GPU-REPLACE_WITH_LOCAL_UUID" and not GPU_UUID.fullmatch(uuid):
        raise ValueError("gpu.uuid must identify one GPU by complete UUID")
    utilization = service["gpu_memory_utilization"]
    if type(utilization) not in (int, float) or not 0 < utilization <= 1:
        raise ValueError("service.gpu_memory_utilization must be in (0,1]")
    nvcc = env["nvcc"]
    if Path(nvcc).name != nvcc or nvcc.startswith("."):
        nvcc = str(relative(nvcc))
    return Settings(
        relative(model["path"]), uuid, nvcc, relative(env["lib_dir"]), relative(env["state_dir"]),
        relative(env["cutlass_include"]) if "cutlass_include" in env else None,
        positive("port", 65535), service["model_name"], positive("max_model_len", 262144),
        positive("token_budget", 2048), positive("max_num_seqs", 8), utilization,
        positive("omp_threads", 128), tuple(sorted(layers)),
    )


def validate_model(root):
    config = json.loads((root / "config.json").read_text())
    text = config["text_config"]
    dims = tuple(text[key] for key in ("hidden_size", "intermediate_size", "num_hidden_layers"))
    if config.get("model_type") != "qwen3_vl" or dims != (4096, 12288, 36):
        raise ValueError("Expected Qwen3-VL with text dimensions 4096/12288 and 36 layers")
    for alternatives in (
        ("tokenizer.json", "tokenizer.model", "vocab.json"),
        ("tokenizer_config.json",),
        ("preprocessor_config.json", "processor_config.json"),
    ):
        if not any((root / path).is_file() for path in alternatives):
            raise ValueError(f"Missing model asset: {' or '.join(alternatives)}")
    index = root / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text())["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Invalid or empty safetensors weight_map")
        shards = set(mapping.values())
    else:
        shards = {"model.safetensors"}
    for shard in sorted(shards):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("Invalid safetensors shard name in model index")
        file = root / shard
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(f"Missing or empty model shard: {shard}")
    return sorted(shards)
