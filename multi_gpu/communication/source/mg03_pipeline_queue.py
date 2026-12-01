# HISTORICAL MG03 DRIVER — NOT A COMPLETE PORTABLE BENCHMARK.
# Original mg03_pipeline_queue.py SHA256 65cebe8479d0ead038b840df6eeda304a623d816d5ee3b592d651956aadbf2f2.
# Public copy: private prior-run path redacted; runtime results are not included.
#!/usr/bin/env python3
import csv,fcntl,hashlib,itertools,json,math,os,re,signal,socket,statistics as st,subprocess as sp,sys,tarfile,tempfile,time,traceback,shutil
from pathlib import Path
ROOT,OUT=map(lambda p:Path(p).resolve(),sys.argv[1:3]); PY=sys.executable
PLAN=[('CHUNK2','native',2,3,60),('CHUNK4','native',4,3,60),('CHUNK8','native',8,3,60),('GEMM2','linear',2,3,60),('GEMM4','linear',4,3,60),('TP_MLP4','mlp',4,3,60)]
LIB=Path.home()/'llm/.venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2'
HASH='19d9851b65feef08fb78280ffc0d3e9067d23bc1c637e4c93e3a6dd6e20b06e6'
NVCC=Path('/usr/local/cuda-12.6/bin/nvcc'); deadline=time.monotonic()+5400
rows=[dict(task=n,state='PENDING',seconds=0,overlap_candidates=0,whole_candidates=0,reason='') for n,*_ in PLAN]
orders=list(itertools.permutations(range(3)))
class SafetyStop(Exception):pass
class Skip(Exception):pass
class Stop(Exception):pass

def atomic(p,s):
    q=p.with_name(p.name+'.tmp');q.write_text(s);q.replace(p)
def log(*a):print(time.strftime('%F %T'),*a,flush=True)
def state(s,current=None,reason=''):
    atomic(OUT/'state.json',json.dumps(dict(state=s,current=current,pid=os.getpid(),reason=reason,updated=time.strftime('%F %T')),indent=2)+'\n')
    p=OUT/'tasks.csv.tmp'
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    p.replace(OUT/'tasks.csv')
def check_stop():
    if (OUT/'STOP_REQUEST').exists() or time.monotonic()>deadline:raise Stop('STOP_REQUEST_OR_BUDGET')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def seal(d):
    atomic(d/'artifact_sha256.txt',''.join(f'{digest(p)}  {p.relative_to(d)}\n' for p in sorted(d.rglob('*')) if p.is_file() and p.name!='artifact_sha256.txt'))
def gpu():
    try:
        s=sp.check_output(['nvidia-smi','--query-gpu=index,temperature.gpu,memory.used,utilization.gpu,power.draw,clocks.sm,clocks.mem,pstate','--format=csv,noheader,nounits'],text=True,timeout=5)
        a=sorted([list(map(str.strip,l.split(','))) for l in s.splitlines() if l.strip()],key=lambda r:int(r[0]));assert [r[0] for r in a]==['0','1'] and all(len(r)==8 for r in a)
        if max(int(r[1]) for r in a)>=80:raise SafetyStop('THERMAL_STOP')
        return a
    except SafetyStop:raise
    except Exception as e:raise SafetyStop('GPU_TELEMETRY_UNAVAILABLE') from e

def admission():
    end=time.monotonic()+900; stable=0
    while stable<3:
        check_stop();a=gpu()
        ps=sp.check_output(['ps','-eo','pid=,args='],text=True,timeout=5)
        active=[l for l in ps.splitlines() if re.search(r'(^|\s)(torchrun|\S*/torchrun|torch\.distributed\.run)(\s|$)|\b(master_adamw|benchmark|controller|probe)\.py\b',l)]
        ok=not active and all(int(r[2])<=lim and int(r[3])<=10 and int(r[1])<=temp for r,lim,temp in zip(a,(512,1800),(50,72)))
        stable=stable+1 if ok else 0;log('IDLE' if ok else 'WAIT_GPU_IDLE',a,active)
        if stable<3:
            if time.monotonic()>=end:raise Skip('GPU_PRECONDITION_TIMEOUT')
            time.sleep(3 if ok else 5)
def terminate(ps):
    for p in ps:
        if p.poll() is None:
            try:os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    for p in ps:
        try:p.wait(timeout=8)
        except sp.TimeoutExpired:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait(timeout=8)
def command(args,path,limit):
    with path.open('w') as f:
        p=sp.Popen(list(map(str,args)),stdout=f,stderr=sp.STDOUT,start_new_session=True)
        try:
            end=time.monotonic()+limit
            while p.poll() is None:
                check_stop()
                if time.monotonic()>end:raise TimeoutError('COMMAND_TIMEOUT')
                time.sleep(.2)
            if p.returncode:raise RuntimeError(f'COMMAND_EXIT_{p.returncode}: {path.name}')
        finally:terminate([p])
def environment(kind):
    env={k:v for k,v in os.environ.items() if not k.startswith(('CUDA_','NCCL_','TORCH_NCCL_'))}
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0,1',OMP_NUM_THREADS='1')
    if kind!='native':
        assert digest(LIB)==HASH
        env.update(NCCL_ALGO='Ring',NCCL_PROTO='Simple',NCCL_BUFFSIZE='8388608',NCCL_CUMEM_ENABLE='0',NCCL_CUMEM_HOST_ENABLE='0',NCCL_IB_DISABLE='1',NCCL_MAX_NCHANNELS='4',NCCL_MIN_NCHANNELS='4',NCCL_NET='Socket',NCCL_P2P_DISABLE='1',NCCL_SHM_DISABLE='0',NCCL_SHM_LOCALITY='2',NCCL_SHM_MEMCPY_MODE='1',NCCL_SHM_USE_CUDA_MEMCPY='0',NCCL_SOCKET_IFNAME='lo',NCCL_DEBUG='INFO',NCCL_DEBUG_SUBSYS='INIT,ENV,GRAPH,SHM,NET',TORCH_NCCL_BLOCKING_WAIT='0',TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
    return env

def block(d,kind,chunks,reps,exe):
    admission();env=environment(kind);atomic(d/'env.json',json.dumps({k:v for k,v in env.items() if k.startswith(('CUDA_','NCCL_','TORCH_NCCL_','OMP_'))},indent=2)+'\n')
    workers=[];logs=[];a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET);a.set_inheritable(False);b.set_inheritable(False)
    with tempfile.TemporaryDirectory(prefix='mg03-pipe-',dir='/dev/shm') as tmp:
        path=Path(tmp)/'shared.bin';size=2*(1048576+8192)
        try:
            if kind=='native':
                with path.open('xb') as f:os.posix_fallocate(f.fileno(),0,size);f.write(b'\xa5'*size);f.flush();inode=os.fstat(f.fileno()).st_ino
            for rank,s in enumerate((a,b)):
                f=(d/f'rank{rank}.log').open('w');logs.append(f)
                args=[str(exe),str(rank),str(path),str(s.fileno()),str(chunks),str(reps)] if kind=='native' else [PY,'-u',str(OUT/'torch_worker.py'),str(rank),str(d),str(s.fileno()),str(chunks),str(reps),kind]
                workers.append(sp.Popen(args,env=env,pass_fds=(s.fileno(),),stdout=f,stderr=sp.STDOUT,start_new_session=True))
            a.close();b.close();end=time.monotonic()+180
            with (d/'telemetry.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow('raw_s gpu temp_c memory_mib util_pct power_w sm_mhz mem_mhz pstate'.split())
                while True:
                    check_stop();g=gpu();w.writerows([[time.clock_gettime(time.CLOCK_MONOTONIC_RAW),*r] for r in g]);f.flush()
                    rc=[p.poll() for p in workers]
                    if any(x not in (0,None) for x in rc):raise RuntimeError(('WORKER_EXIT',rc))
                    if rc==[0,0]:break
                    if time.monotonic()>end:raise TimeoutError('WORKER_TIMEOUT')
                    time.sleep(.5)
            if kind=='native':
                data=path.read_bytes();assert len(data)==size
                for r in (0,1):
                    off=r*(1048576+8192);assert data[off:off+4096]==data[off+4096+1048576:off+8192+1048576]==b'\xa5'*4096
        finally:
            try:terminate(workers)
            except Exception as e:raise SafetyStop('OWN_WORKER_CLEANUP_FAILED') from e
            a.close();b.close()
            for f in logs:f.close()
    texts=[(d/f'rank{r}.log').read_text() for r in (0,1)]
    for r,t in enumerate(texts):
        if kind=='native':
            assert f'REGISTER_OK {r} {workers[r].pid} {inode}' in t
            stress={tuple(map(int,x)) for x in re.findall(r'^STRESS_PASS (\d+) (\d+) (\d+) (\d+)$',t,re.M)}
            assert len(stress)==48 and stress=={(r,b,i,m) for b in (34,8194,1048574,1048576) for i in range(4) for m in range(3)}
            # per triple: 3+2*(chunks+2)=7+2*chunks, not counting any other synchronization
            expected=1+(16+4*(reps+6))*(7+2*chunks)
        else:
            assert f'NCCL_MAP_PASS {r} ' in t
            assert len(re.findall(r'^REFERENCE_PASS ',t,re.M))==12
            expected=1+4*(reps+6)*3
        assert f'DONE {r} {expected}' in t,(r,expected)
        assert not re.search(r'(?m)^(CHECK_FAIL|MISMATCH|Traceback)',t)
        caseids=(8192,32768,262144,1048576) if kind=='native' else (16,128,512,2048)
        assert {tuple(map(int,x)) for x in re.findall(r'^CASE_PASS (\d+) (\d+)$',t,re.M)}=={(r,x) for x in caseids}
    if kind!='native':
        links=re.findall(r'Channel\s+(\d+)\s*:\s*(\d+)\[\d+\]\s*->\s*(\d+)\[\d+\]\s*via\s+(\S+)','\n'.join(texts))
        valid={tuple(map(int,x[:3])) for x in links if x[3]=='SHM/direct/direct'};other=[x for x in links if x[3]!='SHM/direct/direct'];expected={(c,r,1-r) for c in range(4) for r in (0,1)}
        atomic(d/'transport.json',json.dumps(dict(links=sorted(valid),other=other,all_8=valid==expected and not other),indent=2)+'\n');assert valid==expected and not other,'SHM_TRANSPORT_UNVERIFIED'
    atomic(d/'BLOCK_PASS','PASS\n')

def p95(a):return sorted(a)[math.ceil(.95*len(a))-1]
def audit(d,kind,chunks,blocks,reps):
    cases=(8192,32768,262144,1048576) if kind=='native' else (16,128,512,2048)
    keys={(c,i,m) for c in cases for i in range(reps) for m in range(3)};raw=[];result=[]
    for k in range(1,blocks+1):
        bd=d/f'block{k}';assert (bd/'BLOCK_PASS').is_file();z=[]
        for r in (0,1):
            data={};observed={}
            for line in (bd/f'rank{r}.log').read_text().splitlines():
                if not line.startswith('SAMPLE '):continue
                rr,c,i,m,t0,t1,count=map(int,line[7:].split(','));key=(c,i,m)
                assert rr==r and key in keys and key not in data and t1>t0
                assert count==(1 if m==0 else chunks)+(kind=='native')
                data[key]=(t0,t1);observed.setdefault((c,i),[]).append(m);raw.append(dict(block=k,rank=r,case=c,sample=i,mode=m,start_ns=t0,end_ns=t1,count=count))
            assert set(data)==keys
            for (c,i),modes in observed.items():
                assert tuple(modes)==orders[i%6]
                assert all(data[c,i,a][1]<=data[c,i,b][0] for a,b in zip(modes,modes[1:]))
            z.append(data)
        for c in cases:
            vals=[[max(t[c,i,m][1]-t[c,i,m][0] for t in z)/1000 for i in range(reps)] for m in range(3)]
            env=[[ (max(t[c,i,m][1] for t in z)-min(t[c,i,m][0] for t in z))/1000 for i in range(reps)] for m in range(3)]
            for a,b in ((0,1),(1,2),(0,2)):
                x,y=vals[a],vals[b];result.append(dict(block=k,case=c,base=a,test=b,base_p50=st.median(x),test_p50=st.median(y),base_p95=p95(x),test_p95=p95(y),base_envelope_p50=st.median(env[a]),test_envelope_p50=st.median(env[b]),speedup=st.median(x)/st.median(y),tail_ratio=p95(y)/p95(x),wins=sum(v<u for u,v in zip(x,y))))
    assert len(raw)==blocks*len(cases)*reps*3*2
    summary=[]
    for c in cases:
        for a,b in ((0,1),(1,2),(0,2)):
            rr=[r for r in result if (r['case'],r['base'],r['test'])==(c,a,b)];assert len(rr)==blocks
            row=dict(case=c,base=a,test=b,**{key:round(st.median(r[key] for r in rr),4) for key in ('base_p50','test_p50','base_p95','test_p95','base_envelope_p50','test_envelope_p50','speedup')})
            row.update(min_speedup=round(min(r['speedup'] for r in rr),4),max_tail_ratio=round(max(r['tail_ratio'] for r in rr),4),min_wins=min(r['wins'] for r in rr),candidate=int(all(r['speedup']>=1.05 and r['tail_ratio']<=1.1 and r['wins']>=math.ceil(.75*reps) for r in rr)));summary.append(row)
    for name,data in [('raw.csv',raw),('block_summary.csv',result),('summary.csv',summary)]:
        with (d/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    return sum(r['candidate'] for r in summary if (r['base'],r['test'])==(1,2)),sum(r['candidate'] for r in summary if (r['base'],r['test'])==(0,2))

def main():
    prior=ROOT/'results/mg02_nccl_pair_r1_20261129_090122_tdNjY3';assert (prior/'DONE').read_text().strip()=='COMPLETE'
    manifest=prior/'NCCL_PAIR/artifact_sha256.txt'
    for l in manifest.read_text().splitlines():
        h,n=l.split('  ',1);p=manifest.parent/n;assert p.resolve().is_relative_to(manifest.parent.resolve()) and digest(p)==h
    atomic(OUT/'prior.path',str(prior)+'\n');log('PRIOR_EVIDENCE_PASS')
    exe=OUT/'native_worker'; native_error=None; torch_error=None; fatal=''
    atomic(OUT/'source_sha256.txt',''.join(f'{digest(OUT/n)}  {n}\n' for n in ('queue.py','native_worker.cu','torch_worker.py')))
    binary_hash=None
    try:
        if not NVCC.is_file():raise Skip('NVCC_MISSING')
        command([NVCC,'-O3','-std=c++17','-arch=sm_86','-Xcompiler=-pthread',OUT/'native_worker.cu','-o',exe],OUT/'native_build.log',120)
        binary_hash=digest(exe);atomic(OUT/'native_binary.sha256',binary_hash+'  native_worker\n')
    except Stop:raise
    except Exception as e:native_error=str(e);log('NATIVE_BUILD_UNAVAILABLE',native_error)
    for idx,(name,kind,chunks,blocks,reps) in enumerate(PLAN):
        rec=rows[idx];d=OUT/name;d.mkdir();start=time.monotonic()
        try:
            if fatal:raise Skip(fatal)
            check_stop()
            if kind=='native' and native_error:raise Skip(native_error)
            if kind!='native' and torch_error:raise Skip(torch_error)
            if kind!='native' and (not LIB.is_file() or digest(LIB)!=HASH):raise Skip('NCCL_LIBRARY_UNAVAILABLE_OR_CHANGED')
            rec.update(state='RUNNING');state('RUNNING',name);log('START',name)
            atomic(d/'config.json',json.dumps(dict(kind=kind,chunks=chunks,blocks=blocks,reps=reps,case_unit='bytes' if kind=='native' else 'rows',modes={'0':'whole','1':'serial_chunks','2':'overlap_chunks'}),indent=2)+'\n')
            for k in range(1,blocks+1):
                check_stop();bd=d/f'block{k}';bd.mkdir();log(name,'BLOCK',k,'/',blocks)
                if kind=='native':assert digest(exe)==binary_hash
                block(bd,kind,chunks,reps,exe)
            a,b=audit(d,kind,chunks,blocks,reps);rec.update(state='PASS' if a or b else 'NO_GAIN',overlap_candidates=a,whole_candidates=b)
        except Skip as e:rec.update(state='SKIPPED',reason=str(e))
        except (Stop,SafetyStop) as e: fatal=str(e);rec.update(state='FAILED',reason=fatal);atomic(d/'error.txt',traceback.format_exc())
        except Exception as e:
            rec.update(state='FAILED',reason=str(e));atomic(d/'error.txt',traceback.format_exc())
            # Import/runtime/library failures in the common torch worker are not candidate-specific.
            if kind!='native' and any('ModuleNotFoundError' in p.read_text(errors='replace') or 'ImportError' in p.read_text(errors='replace') for p in d.glob('block*/rank*.log')):torch_error='COMMON_TORCH_IMPORT_FAILED'
        finally:
            rec['seconds']=round(time.monotonic()-start,1);seal(d);state('RUNNING',name);log('END',name,rec)
    return fatal

if __name__=='__main__':
    final='COMPLETE';reason='';lock=(ROOT/'results/.mg02_project_queue.lock').open('a');held=False
    try:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);held=True
        except BlockingIOError:raise Stop('ANOTHER_QUEUE_RUNNING')
        atomic(ROOT/'results/mg03_pipeline_latest.path',str(OUT)+'\n');state('RUNNING','PREFLIGHT')
        def interrupted(sig,frame):raise Stop(f'SIGNAL_{sig}')
        signal.signal(signal.SIGTERM,interrupted)
        reason=main();final='STOPPED' if reason else 'COMPLETE_WITH_FAILURES' if any(r['state'] in ('FAILED','SKIPPED') for r in rows) else 'COMPLETE'
    except Exception as e:
        reason=str(e);final='STOPPED' if isinstance(e,Stop) else 'COMPLETE_WITH_FAILURES';atomic(OUT/'error.txt',traceback.format_exc())
    finally:
        for r in rows:
            if r['state'] in ('PENDING','RUNNING'):r.update(state='SKIPPED' if r['state']=='PENDING' else 'FAILED',reason=reason or 'SUPERVISOR_INTERRUPTED')
        state(final,reason=reason)
        try:
            archive=Path(str(OUT)+'.tar.gz')
            with tarfile.open(archive,'w:gz') as t:t.add(OUT,arcname=OUT.name)
            atomic(OUT/'archive.path',str(archive)+'\n')
        except Exception:final='COMPLETE_WITH_FAILURES';atomic(OUT/'archive_error.txt',traceback.format_exc());state(final,reason='ARCHIVE_ERROR')
        atomic(OUT/'DONE',final+'\n');log('QUEUE_FINISHED',final,OUT);lock.close()
    sys.exit(0 if final=='COMPLETE' else 1)
