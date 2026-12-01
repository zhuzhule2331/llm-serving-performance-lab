import importlib.abc, importlib.util, importlib.machinery, os, pathlib, sys
class _MG04PPFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != 'vllm.model_executor.models.qwen3_vl': return None
        class Loader(importlib.machinery.SourceFileLoader):
            def get_code(self, fullname):
                p=pathlib.Path(self.path)
                print('MG04_PP_PATCH_APPLIED pid='+str(os.getpid())+' path='+str(p), flush=True)
                return compile(p.read_bytes(),str(p),'exec')
        p=str(pathlib.Path(__file__).with_name('qwen3_vl_patched.py'))
        return importlib.util.spec_from_file_location(fullname,p,loader=Loader(fullname,p))
sys.meta_path.insert(0,_MG04PPFinder())
