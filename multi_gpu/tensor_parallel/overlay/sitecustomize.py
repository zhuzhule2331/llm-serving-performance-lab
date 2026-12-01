import hashlib, importlib.util, os, pathlib, sys
try:
    root=pathlib.Path(__file__).resolve().parent
    p=root/'mlp_w8_pilot'/'__init__.py'
    k=p.parent/'e5j_generated_kernels.py'
    for f,key in [(p,'E5L_EXPECTED_SHA256'),(k,'MG04_TP_W8_KERNEL_SHA256')]:
        assert hashlib.sha256(f.read_bytes()).hexdigest()==os.environ[key],key
    spec=importlib.util.spec_from_file_location('mlp_w8_pilot',p,submodule_search_locations=[str(p.parent)])
    mod=importlib.util.module_from_spec(spec);sys.modules['mlp_w8_pilot']=mod;spec.loader.exec_module(mod)
    print('[MG04-TP-W8-BOOT] PID='+str(os.getpid())+' SHA256='+os.environ['E5L_EXPECTED_SHA256'],flush=True)
except Exception as e:
    print('MG04_TP_W8_BOOT_FAILURE',repr(e),file=sys.stderr,flush=True);os._exit(78)
