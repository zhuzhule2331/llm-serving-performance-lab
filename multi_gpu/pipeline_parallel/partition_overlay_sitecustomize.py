# Cleaned public reference for the R7 get_pp_indices tracing hook.
# Original hook SHA256: ff010da4b6a95d551cb8abe301f9a7c43d9a7e5cee633dcf472cfce4061b2484.
# No absolute server path is present in this public copy.
import importlib.abc, importlib.util, importlib.machinery, pathlib, sys

def _vllm_utils_path():
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("vllm is not installed")
    return pathlib.Path(next(iter(spec.submodule_search_locations))) / "distributed" / "utils.py"

class _PartitionFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "vllm.distributed.utils":
            return None
        target_path = _vllm_utils_path()
        overlay = pathlib.Path(__file__).with_name("partition_patched.py")
        class Loader(importlib.machinery.SourceFileLoader):
            def get_code(self, name):
                return compile(overlay.read_bytes(), str(target_path), "exec")
        return importlib.util.spec_from_file_location(fullname, target_path, loader=Loader(fullname, str(target_path)))

sys.meta_path.insert(0, _PartitionFinder())
