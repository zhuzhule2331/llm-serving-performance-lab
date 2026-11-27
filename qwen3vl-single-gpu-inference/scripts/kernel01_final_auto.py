#!/usr/bin/env python3
"""GPU0-only final experiment controller. Run with the server's existing venv.
No clock/power changes. Each job is isolated in its own process group.
"""
import argparse, ast, concurrent.futures as cf, contextlib, csv, fcntl, hashlib, json, math, os, re, signal, socket, statistics, subprocess, sys, threading, time, traceback
from pathlib import Path

ROOT = Path.home() / 'llm/vlm_teaching_lab/perf_lab'
GPU = 'GPU-REPLACE_WITH_LOCAL_UUID'
GPU1 = 'GPU-REPLACE_WITH_LOCAL_UUID'
PORT = 8019
ARMS = ('B2','B4','B5')
PERF = 'kernel01_09c2_QfpYBN'
ABL = 'kernel01_09c3_fix_IVsDp4'
QUAL = 'kernel01_09c1_resume_ZNSOv0'
HYB = 'kernel01_09b2_vKRF0Z'
QUIET = 'kernel01_09c1_dynamic_quiet_ZNSOv0'
HIST = 'kernel01_09h1_fix_qFEtwC'
PIN = {f'{PERF}/performance_lab.py':'caf4087132dbcdbce24b16604bceb0a75db7228bc627319ab532de4975ea54e2',f'{ABL}/ablation_results.json':'4199164a5970dce74c6be40c43362e0d1e50192d26cbc8df8b567ce5ac741081',f'{QUAL}/quality_results_qualified.json':'f23c9464a3e59f7bf766b1657041f081a325164e81800f888c3f6085c402e9b2',f'{QUIET}/mlp_w8_pilot/__init__.py':'0579d1784cad8c79534343d07be658a292e74e368749f84491d9edfb92294183',f'{HIST}/hardware_analysis_recovered.json':'1588582cf6678b32f6045604d9bb3de04bda2f6afb413d1bae47de605b8bef08',f'{ABL}/candidate_provenance.json':'dad4f190b25eaa3d95a52e958908c49c4826685e3cc9564291f17d41b7244868'}
SLO = dict(ttft_ms=500,tpot_ms=40,e2e_ms=3000,max_content_gap_ms=250)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def save(p,x):
    p=Path(p); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)); t.replace(p)
def append(p,x):
    with Path(p).open('a') as f: f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
def now():
    a=time.perf_counter_ns(); w=time.time_ns(); b=time.perf_counter_ns()
    return dict(mono_ns=(a+b)//2,wall_ns=w,uncertainty_ns=(b-a)//2)
def cmd(args,timeout=10): return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT,timeout=timeout).strip()
def gpu_query(fields):
    v=cmd(['nvidia-smi','--query-gpu='+','.join(fields),'--format=csv,noheader,nounits'])
    return [dict(zip(fields,[x.strip() for x in row])) for row in csv.reader(v.splitlines())]
def safety(idle=True):
    rows={r['uuid']:r for r in gpu_query(['uuid','power.limit','memory.used','utilization.gpu','temperature.gpu'])}
    for g,w in [(GPU,220),(GPU1,200)]:
        if abs(float(rows[g]['power.limit'])-w)>.1: raise RuntimeError('POWER_CONTRACT_MISMATCH '+g)
    r=rows[GPU]
    if float(r['temperature.gpu'])>=83: raise RuntimeError('GPU0_TEMPERATURE_GUARD')
    if idle:
        if float(r['memory.used'])>256 or float(r['utilization.gpu'])!=0: raise RuntimeError('GPU0_BUSY '+str(r))
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(('127.0.0.1',PORT)); s.listen(1)
    return rows

def snapshot(d):
    d.mkdir(parents=True,exist_ok=True)
    for name,args in [('gpu',['nvidia-smi','-q']),('topology',['nvidia-smi','topo','-m']),('cpu',['lscpu']),('cores',['lscpu','-e']),('nproc',['nproc']),('memory',['free','-h']),('processes',['ps','-eo','pid,psr,pcpu,pmem,nlwp,comm','--sort=-pcpu'])]:
        try: (d/(name+'.txt')).write_text(cmd(args)+'\n')
        except Exception as e: (d/(name+'.txt')).write_text(repr(e))
    save(d/'contract.json',dict(clock=now(),affinity=sorted(os.sched_getaffinity(0)),omp=os.getenv('OMP_NUM_THREADS'),mkl=os.getenv('MKL_NUM_THREADS'),cpu_count=os.cpu_count(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip()))

# Verify original runtime files; no changes to source or kernel binaries.
def verify(arm=None):
    for name,expected in PIN.items():
        if arm!='B5' and name in (f'{ABL}/candidate_provenance.json', f'{ABL}/ablation_results.json'): continue
        if name.startswith(HIST+'/'): continue  # historical telemetry is not a live execution prerequisite
        if sha(ROOT/name)!=expected: raise RuntimeError('SOURCE_HASH_MISMATCH '+name)
    if arm=='B5':
        r=load(ROOT/ABL/'candidate_provenance.json')['B5']; p=Path(r['path']).resolve()
        if not p.is_relative_to(ROOT.resolve()): raise RuntimeError('OVERLAY_OUTSIDE_ROOT')
        for name,key in [('mlp_w8_pilot/__init__.py','plugin_sha256'),('hybrid_adapter.py','adapter_sha256'),('runtime_policy.json','policy_sha256')]:
            if sha(p/name)!=r[key]: raise RuntimeError('B5_HASH_MISMATCH '+name)
        # Same numerical helpers and binaries as verified original Hybrid.
        for f in (ROOT/HYB).glob('*.so'):
            if sha(f)!=sha(p/f.name): raise RuntimeError('B5_BINARY_MISMATCH '+f.name)
        for name in ['hybrid_entry.py','hybrid_ops.py','strict_activation.py','graph_audit.py']:
            if sha(ROOT/HYB/name)!=sha(p/name): raise RuntimeError('B5_HELPER_MISMATCH '+name)
        proof=load(ROOT/ABL/'probe_B5/proof.json')
        if proof['capture_coverage']!={'M=8:A8_TT':36,'M=4:A8_TT':36,'M=2:A8_TT':36,'M=1:A16_V7':36}: raise RuntimeError('B5_GRAPH_PROOF_MISMATCH')
        if sha(ROOT/ABL/'probe_B5/server.log')!=proof['server_log_sha256']: raise RuntimeError('B5_GRAPH_LOG_MISMATCH')
    if arm in ('B4','B5'):
        r=load(ROOT/HYB/'compiled_model_results.json')
        if sha(ROOT/HYB/'mlp_w8_pilot/__init__.py')!=r['plugin_sha256']: raise RuntimeError('HYBRID_HASH_MISMATCH')

def prefix(path,kind,d):
    # Execute only the previously validated controller's setup/functions, never its phase loop.
    source=path.read_text(); tree=ast.parse(source)
    if kind=='perf':
        stop=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='phases' for t in n.targets))
    else:
        stop=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PLAN' for t in n.targets))
    nodes=[n for n in tree.body if n.lineno<stop.lineno]
    if kind=='perf':
        # Its original WORK is derived from __file__; substitute only directory binding.
        for n in nodes:
            if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('WORK','ROOT') for t in n.targets):
                name=n.targets[0].id; n.value=ast.parse('Path('+repr(str(d if name=='WORK' else ROOT))+')',mode='eval').body
    else:
        os.environ.update(PERF_ROOT=str(ROOT),QUALITY_ROOT=str(d),VALIDATED_ROOT=str(ROOT/HYB),BENCH_GPU_UUID=GPU)
    ns={'__file__':str(path),'__name__':'__final_reused_controller__'}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),ns)
    if kind=='perf':
        n=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='summarize')
        exec(compile(ast.Module(body=[n],type_ignores=[]),str(path),'exec'),ns)
    return ns

def init_perf(d,arm,omp):
    p=prefix(ROOT/PERF/'performance_lab.py','perf',d)
    if arm=='B5':
        r=load(ROOT/ABL/'candidate_provenance.json')['B5']; p.update(HYBRID=Path(r['path']),HYBRID_SHA=r['plugin_sha256']); p['VARIANTS']['B5']=('HYBRID',True)
    env,cwd=p['make_env'](arm,d)
    env['OMP_NUM_THREADS']=str(omp)
    # Keep other thread settings unchanged; record effective inherited config.
    return p,env,cwd

def read_proc(pid):
    base=Path('/proc')/str(pid); out={}
    try:
        for t in (base/'task').iterdir():
            try:
                st=(t/'stat').read_text().rsplit(')',1)[1].split(); status=(t/'status').read_text().splitlines()
                out[t.name]={'ticks':int(st[11])+int(st[12]),'cpu':int(st[36]),'context_switches':{line.split(':')[0]:int(line.split(':')[1]) for line in status if line.startswith(('voluntary_ctxt_switches:','nonvoluntary_ctxt_switches:'))}}
            except (OSError,ValueError,IndexError): pass
        return dict(threads=out,affinity=sorted(os.sched_getaffinity(pid)))
    except (OSError,ValueError): return None

def monitor(d,server,stop,alerts):
    fields=['uuid','power.limit','power.draw','clocks.sm','clocks.mem','temperature.gpu','utilization.gpu','memory.used','clocks_event_reasons.sw_power_cap']
    engine=None; count=0
    while not stop.is_set():
        start=now(); error=None; rows=[]
        try: rows=gpu_query(fields)
        except Exception as e: error=repr(e)
        end=now()
        if rows:
            try:
                by={r['uuid']:r for r in rows}
                if abs(float(by[GPU]['power.limit'])-220)>.1 or abs(float(by[GPU1]['power.limit'])-200)>.1: alerts.append('POWER_CONTRACT_CHANGED')
                if float(by[GPU]['temperature.gpu'])>=83: alerts.append('GPU0_TEMPERATURE_GUARD')
            except (KeyError,ValueError): pass
        if engine is None:
            try:
                ids=re.findall(r'EngineCore pid=(\d+)',(d/'server.log').read_text(errors='replace'))
                if ids: engine=int(ids[-1])
            except OSError: pass
        cpu_start=now(); cpu=[line for line in Path('/proc/stat').read_text().splitlines() if line.startswith(('cpu','ctxt','procs_running','procs_blocked'))]
        mem=[line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:','SwapFree:'))]
        vm=[line for line in Path('/proc/vmstat').read_text().splitlines() if line.startswith(('pswpin ','pswpout '))]
        procs={str(pid):read_proc(pid) for pid in [server.pid,engine] if pid is not None}
        append(d/'telemetry.jsonl',dict(gpu_start=start,gpu_end=end,gpu=rows,gpu_error=error,cpu_start=cpu_start,cpu_end=now(),cpu=cpu,mem=mem,vm=vm,processes=procs))
        count+=1
        if alerts:
            if server.poll() is None: server.terminate()
            break
        stop.wait(.5)

@contextlib.contextmanager
def service(d,p,env,cwd,arm,command):
    safety(); snapshot(d/'before')
    save(d/'launch.json',dict(command=command,arm=arm,cwd=str(cwd),environment={k:v for k,v in env.items() if k.startswith(('OMP_','MKL_','VLLM_','CUDA_','MLP_W8_','E5L_','HYBRID_'))}))
    stop=threading.Event(); alerts=[]; thread=None
    with (d/'server.log').open('w') as f:
        # Same process group as worker: supervisor can clean all owned descendants on timeout.
        server=subprocess.Popen(command,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT)
        thread=threading.Thread(target=monitor,args=(d,server,stop,alerts),daemon=True); thread.start()
        started=time.monotonic(); ready=False
        def check():
            if alerts: raise RuntimeError(str(alerts))
            if server.poll() is not None: raise RuntimeError('SERVER_EXIT '+str(server.returncode))
            if not thread.is_alive(): raise RuntimeError('TELEMETRY_THREAD_EXIT')
        try:
            while time.monotonic()-started<1800:
                check()
                try: ready=p['MODEL_NAME'] in {x['id'] for x in p['get_json']('/v1/models')['data']}
                except Exception: ready=False
                if ready: break
                time.sleep(2)
            if not ready: raise TimeoutError('SERVER_STARTUP_TIMEOUT')
            identity=p['audit_server'](d/'server.log',arm)
            save(d/'ready.json',dict(clock=now(),startup_s=time.monotonic()-started,identity=identity))
            yield check
            check(); save(d/'identity.json',p['audit_server'](d/'server.log',arm))
        finally:
            stop.set(); thread.join(15)
            if server.poll() is None:
                server.terminate()
                try: server.wait(30)
                except subprocess.TimeoutExpired: server.kill(); server.wait(10)
            snapshot(d/'after')

def timed_wave(p,workload,c,w,tokens):
    a=now(); out=p['run_wave'](workload,c,w,tokens); b=now()
    out.update(clock_start=a,clock_end=b,wall_wave_s=(b['wall_ns']-a['wall_ns'])/1e9,mono_wave_s=(b['mono_ns']-a['mono_ns'])/1e9)
    return out

def perf_job(d,p,check):
    groups=[]; counts=0
    for workload,c,n,tokens in p['CONFIGS']:
        check(); timed_wave(p,workload,c,-1,tokens); time.sleep(1); waves=[]
        for w in range(n):
            check(); row=timed_wave(p,workload,c,w,tokens); append(d/'waves.jsonl',row); waves.append(row); counts+=len(row['requests']); time.sleep(.25)
        s=p['summarize'](waves); s.update(workload=workload,concurrency=c,wall_wave_tok_s=sum(w['output_tokens'] for w in waves)/sum(w['wall_wave_s'] for w in waves)); groups.append(s)
    if counts!=49: raise RuntimeError('PERF_COUNT_MISMATCH')
    return dict(groups=groups,requests=counts,raw_sha256=sha(d/'waves.jsonl'))

def quality_job(d,q,check,c):
    rows=[]
    for case in q['WARMUP']:
        check(); q['ask'](case,'warmup')
    measured=q['MEASURED']; assert len(measured)==64
    for i in range(0,64,c):
        check(); batch=measured[i:i+c]
        if c==1: out=[q['ask'](batch[0],'measured')]
        else:
            barrier=threading.Barrier(c)
            def f(case): barrier.wait(30); return q['ask'](case,'measured')
            with cf.ThreadPoolExecutor(max_workers=c) as pool: out=list(pool.map(f,batch))
        for r in out: append(d/'predictions.jsonl',r); rows.append(r)
    assert len(rows)==64 and [r['id'] for r in rows]==[r['id'] for r in measured]
    return dict(requests=64,exact=sum(r['exact'] for r in rows),relaxed=sum(r['relaxed'] for r in rows),truncated=sum(r['truncated'] for r in rows),errors=sum(r['error'] is not None for r in rows),raw_sha256=sha(d/'predictions.jsonl'))

def pressure_rate(d,p,check,rate,round_id):
    # 20-second deterministic open-loop cohort; no waiting for a free slot.
    seconds=20; n=rate*seconds; limit=32; pending=[]; rows=[]; warm=p['run_wave']('TEXT',4,-3,48); time.sleep(1)
    t0=time.perf_counter()+.5; wall0=now()
    def task(payload,scheduled,i):
        try:
            r=p['stream_request'](payload); r.update(id=i,scheduled=scheduled,ok=True,queue_ms=(r['started']-scheduled)*1000)
            r['offered_ttft_ms']=r['queue_ms']+r['ttft_ms']; r['offered_e2e_ms']=(r['ended']-scheduled)*1000
            r['slo']=r['offered_ttft_ms']<=SLO['ttft_ms'] and r['tpot_ms']<=SLO['tpot_ms'] and r['offered_e2e_ms']<=SLO['e2e_ms'] and max(r['content_gap_ms'],default=0)<=SLO['max_content_gap_ms']
            return r
        except Exception as e: return dict(id=i,scheduled=scheduled,ok=False,slo=False,error=repr(e),ended=time.perf_counter(),payload_sha256=hashlib.sha256(json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode()).hexdigest())
    with cf.ThreadPoolExecutor(max_workers=limit) as pool:
        for i in range(n):
            check(); due=t0+i/rate; delay=due-time.perf_counter()
            if delay>0: time.sleep(delay)
            remaining=[]
            for f in pending:
                if f.done():
                    row=f.result(); rows.append(row); append(d/f'rate_{rate}.jsonl',row)
                else: remaining.append(f)
            pending=remaining
            # Frozen pattern across arms, 20% image; unique prompt tags.
            workload='IMAGE' if i%5==0 else 'TEXT'; tokens=32 if workload=='IMAGE' else 48
            payload=p['make_payload'](workload,8,10000+rate*1000+i,i%8,tokens)
            ph=hashlib.sha256(json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
            if len(pending)>=limit or time.perf_counter()-due>1/rate:
                row=dict(id=i,scheduled=due,ok=False,slo=False,rejected=True,ended=time.perf_counter(),payload_sha256=ph); rows.append(row); append(d/f'rate_{rate}.jsonl',row); continue
            pending.append(pool.submit(task,payload,due,i))
        for f in cf.as_completed(pending):
            row=f.result(); rows.append(row); append(d/f'rate_{rate}.jsonl',row)
    end=max(t0+seconds,max(r['ended'] for r in rows)); rows.sort(key=lambda r:r['id']); assert len(rows)==n
    ok=[r for r in rows if r['ok']]; good=sum(r['slo'] for r in rows); within=sum(r['slo'] and r['ended']<=t0+seconds for r in rows)
    result=dict(rate=rate,offered=n,success=len(ok),rejected=sum(r.get('rejected',False) for r in rows),errors=n-len(ok)-sum(r.get('rejected',False) for r in rows),slo_good=good,slo_fraction=good/n,cohort_goodput=good/(end-t0),window_goodput=within/seconds,output_tok_s=sum(r['completion_tokens'] for r in ok)/(end-t0),clock_start=wall0,clock_end=now(),raw_sha256=sha(d/f'rate_{rate}.jsonl'))
    for field in ('offered_ttft_ms','offered_e2e_ms','tpot_ms','queue_ms'):
        result[field+'_p95']=p['percentile']([r[field] for r in ok],.95) if ok else None
    return result

def telemetry_report(d):
    rows=[json.loads(line) for line in (d/'telemetry.jsonl').read_text().splitlines() if line.strip()]; valid=[r for r in rows if r['gpu']]; active=[]
    for r in valid:
        for g in r['gpu']:
            if g['uuid']==GPU:
                try:
                    if float(g['utilization.gpu'])>=50: active.append(g)
                except ValueError: pass
    def stats(key):
        vals=[]
        for g in active:
            try: vals.append(float(g[key]))
            except (KeyError,ValueError): pass
        return dict(n=len(vals),median=statistics.median(vals) if vals else None,min=min(vals) if vals else None,max=max(vals) if vals else None)
    cap=[g['clocks_event_reasons.sw_power_cap'].lower() for g in active if g['clocks_event_reasons.sw_power_cap'].lower() in ('active','not active')]
    return dict(samples=len(rows),gpu_samples=len(valid),active_samples=len(active),sm=stats('clocks.sm'),memory=stats('clocks.mem'),power=stats('power.draw'),temperature=stats('temperature.gpu'),cap_active_fraction=cap.count('active')/len(cap) if cap else None,raw_sha256=sha(d/'telemetry.jsonl'))

def worker(d,j):
    sys.path.insert(0,str(ROOT))
    verify(j['arm']); safety(); p,env,cwd=init_perf(d,j['arm'],j['omp']); q=None
    if j['kind']=='quality': q=prefix(ROOT/QUAL/'quality_lab.py','quality',d)
    command=q['command'] if q else p['make_command'](True)
    with service(d,p,env,cwd,j['arm'],command) as check:
        if j['kind'] in ('hardware','cpu'): result=perf_job(d,p,check)
        elif q: result=quality_job(d,q,check,j['c'])
        else:
            rates=[]
            for rate in (2,5,9):
                check(); rates.append(pressure_rate(d,p,check,rate,j['round'])); save(d/'pressure_partial.json',rates)
            result=dict(rates=rates)
    result.update(job=j,telemetry=telemetry_report(d))
    if result['telemetry']['gpu_samples']==0: raise RuntimeError('NO_GPU_TELEMETRY')
    # Raw artifact checksums: only mark success after all checks and normal cleanup.
    result['files']={f.name:sha(f) for f in d.iterdir() if f.is_file() and f.name not in ('worker.log','result.json')}
    save(d/'result.json',result)
    print('JOB_ARTIFACT_PASS',j['id'],flush=True)

def plan():
    jobs=[]
    def add(kind,arm,r=1,omp=4,c=None,deps=()):
        ident=f'{kind}_R{r}_{arm}_omp{omp}'+(f'_C{c}' if c else '')
        jobs.append(dict(id=ident,kind=kind,arm=arm,round=r,omp=omp,c=c,deps=list(deps))); return ident
    h={a:[] for a in ARMS}; q={a:[] for a in ARMS}
    for r,order in [(1,ARMS),(2,ARMS[::-1])]:
        for a in order: h[a].append(add('hardware',a,r))
    # OMP=4 uses matched hardware B2 phases as the control; other values in reversed order.
    for r,order in [(1,(1,2,8)),(2,(8,2,1))]:
        for omp in order: add('cpu','B2',r,omp,deps=h['B2'])
    for a in ARMS:
        for c in (1,4): q[a].append(add('quality',a,c=c,deps=h[a]))
    for r,order in [(1,ARMS),(2,ARMS[::-1])]:
        for a in order: add('pressure',a,r,deps=h[a]+q[a])
    return jobs

def valid_result(d,j):
    r=load(d/'result.json')
    if r['job']!=j: raise RuntimeError('JOB_CONFIG_MISMATCH')
    if not r['files']: raise RuntimeError('EMPTY_ARTIFACT_MANIFEST')
    for f,h in r['files'].items():
        if Path(f).name!=f or sha(d/f)!=h: raise RuntimeError('RESULT_HASH_MISMATCH '+f)
    if j['kind'] in ('hardware','cpu') and r['requests']!=49: raise RuntimeError('BAD_PERF_COUNT')
    if j['kind']=='quality' and (r['requests']!=64 or r['errors'] or r['truncated']): raise RuntimeError('QUALITY_REQUEST_OR_TRUNCATION_GATE')
    if j['kind']=='pressure' and ([x['rate'] for x in r['rates']]!=[2,5,9] or any(x['offered']!=x['rate']*20 for x in r['rates'])): raise RuntimeError('BAD_PRESSURE_COUNT')
    return r

def group_cleanup(pid):
    # Group was created by our Popen(start_new_session=True), never a user-supplied PID.
    try: os.killpg(pid,signal.SIGTERM)
    except ProcessLookupError: return
    for _ in range(20):
        try: os.killpg(pid,0)
        except ProcessLookupError: return
        time.sleep(.25)
    try: os.killpg(pid,signal.SIGKILL)
    except ProcessLookupError: pass
    time.sleep(.5)

def idle_retry():
    last=None
    for _ in range(30):
        try: safety(); return
        except Exception as e: last=e; time.sleep(1)
    raise RuntimeError('RESOURCE_NOT_SAFE_AFTER_JOB '+repr(last))

def summarize_cpu(d):
    # Raw thread/cpu samples remain authoritative. Derive busiest observed threads in the measured phase.
    result={}; raw=d/'telemetry.jsonl'
    if not raw.exists(): return result
    rows=[json.loads(x) for x in raw.read_text().splitlines() if x.strip()]
    wavefile=d/'waves.jsonl'; windows=[]
    if wavefile.exists():
        for line in wavefile.read_text().splitlines():
            w=json.loads(line); windows.append((w['clock_start']['mono_ns'],w['clock_end']['mono_ns']))
    if not windows: return result
    hz=os.sysconf('SC_CLK_TCK'); thread_peaks={}; core_peaks={}; gpu=[]; wall_ratios=[]
    for lo,hi in windows:
        selected=[r for r in rows if lo<=r['gpu_start']['mono_ns'] and r['gpu_end']['mono_ns']<=hi]
        for r in selected:
            gpu.extend(g for g in r['gpu'] if g['uuid']==GPU)
    for a,b in zip(rows,rows[1:]):
        lo=a['cpu_start']['mono_ns']; hi=b['cpu_end']['mono_ns']; dt=(b['cpu_start']['mono_ns']-lo)/1e9
        if dt<=0 or not any(x<=lo and hi<=y for x,y in windows): continue
        for pid,pr in b['processes'].items():
            prev=a['processes'].get(pid)
            if not pr or not prev: continue
            for tid,st in pr['threads'].items():
                old=prev['threads'].get(tid)
                if old:
                    val=(st['ticks']-old['ticks'])/hz/dt*100
                    if val>=0: thread_peaks[f'{pid}/{tid}']=max(thread_peaks.get(f'{pid}/{tid}',0),val)
        aa={x.split()[0]:list(map(int,x.split()[1:])) for x in a['cpu'] if x.startswith('cpu')}
        for x in b['cpu']:
            if not x.startswith('cpu'): continue
            k,*v=x.split(); old=aa.get(k)
            if old:
                delta=[int(i)-j for i,j in zip(v,old)][:8]; total=sum(delta)
                if total>0 and min(delta)>=0: core_peaks[k]=max(core_peaks.get(k,0),100*(1-(delta[3]+delta[4])/total))
    def med(key):
        vals=[]
        for g in gpu:
            try: vals.append(float(g[key]))
            except (ValueError,KeyError): pass
        return statistics.median(vals) if vals else None
    for line in wavefile.read_text().splitlines():
        w=json.loads(line)
        if w['mono_wave_s']>0: wall_ratios.append(w['wall_wave_s']/w['mono_wave_s'])
    cap=[g['clocks_event_reasons.sw_power_cap'].lower() for g in gpu if g.get('clocks_event_reasons.sw_power_cap','').lower() in ('active','not active')]
    return dict(measured_gpu_samples=len(gpu),sm_median=med('clocks.sm'),power_median=med('power.draw'),memory_median=med('clocks.mem'),power_cap_fraction=cap.count('active')/len(cap) if cap else None,top_thread_cpu_pct=sorted(thread_peaks.items(),key=lambda x:-x[1])[:10],top_core_cpu_pct=sorted(core_peaks.items(),key=lambda x:-x[1])[:10],wall_mono_ratio_median=statistics.median(wall_ratios),wall_mono_ratio_range=[min(wall_ratios),max(wall_ratios)])

def rows_jsonl(p): return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def contract(r): return {(x['workload'],x['concurrency'],x['wave'],x['lane']):(x['payload_sha256'],x['prompt_tokens'],x['completion_tokens']) for w in r for x in w['requests']}
def pair_quality(a,b):
    aa={r['id']:r for r in a}; bb={r['id']:r for r in b}; assert len(aa)==len(bb)==64 and aa.keys()==bb.keys()
    for k in aa:
        for field in ('payload_sha256','image_sha256','answers'): assert aa[k][field]==bb[k][field]
    out={'agreement':sum(aa[k]['normalized_answer']==bb[k]['normalized_answer'] for k in aa)}
    for metric in ('exact','relaxed'):
        lost=sum(aa[k][metric] and not bb[k][metric] for k in aa); gained=sum(bb[k][metric] and not aa[k][metric] for k in aa); n=lost+gained
        out[metric]=dict(lost=lost,gained=gained,net=gained-lost,p=min(1,2*sum(math.comb(n,i) for i in range(min(lost,gained)+1))/2**n) if n else 1)
    return out

def report(work,states,clock_mode):
    results={}; issues=[]; telemetry={}; perf={}; qrows={}; pressure={}; cpus={}; canonical=None; pressure_contracts={}
    for j in plan():
        ident=j['id']; state=states.get(ident,{})
        if state.get('status')!='PASS': continue
        d=work/ident
        try:
            r=valid_result(d,j); results[ident]=r
            if j['kind'] in ('hardware','cpu'):
                raw=rows_jsonl(d/'waves.jsonl'); c=contract(raw)
                assert len(c)==49
                if canonical is None: canonical=c
                assert c==canonical, 'UNMATCHED_PAYLOAD_OR_TOKEN_COUNT'
                telemetry[ident]=summarize_cpu(d)
                target=perf if j['kind']=='hardware' else cpus
                target.setdefault((j['arm'],j['omp']),{})[j['round']]=r['groups']
            elif j['kind']=='quality': qrows[j['arm'],j['c']]=rows_jsonl(d/'predictions.jsonl')
            else:
                for x in r['rates']:
                    rr=rows_jsonl(d/f"rate_{x['rate']}.jsonl"); cc={v['id']:v['payload_sha256'] for v in rr}; assert len(cc)==x['offered']
                    if x['rate'] in pressure_contracts: assert cc==pressure_contracts[x['rate']], 'PRESSURE_PAYLOAD_MISMATCH'
                    else: pressure_contracts[x['rate']]=cc
                pressure[j['arm'],j['round']]=r['rates']
        except Exception as e:
            results.pop(ident,None); issues.append([ident,repr(e)])
    if ('B2',4) in perf: cpus['B2',4]=perf['B2',4]
    comparisons=[]; cpu_comparisons=[]; qcompare=[]; recommended=[]
    def ratios(a,b):
        out=[]
        for rr in (1,2):
            if rr not in a or rr not in b: return []
            base={(g['workload'],g['concurrency']):g for g in a[rr]}
            for g in b[rr]:
                x=base[g['workload'],g['concurrency']]
                out.append(dict(round=rr,workload=g['workload'],c=g['concurrency'],throughput_ratio=g['output_tok_s']/x['output_tok_s'],wall_throughput_ratio=g['wall_wave_tok_s']/x['wall_wave_tok_s'],ttft_speedup=x['ttft_ms_p50']/g['ttft_ms_p50'],tpot_speedup=x['tpot_ms_p50']/g['tpot_ms_p50']))
        return out
    if ('B2',4) in perf:
        for arm in ('B4','B5'):
            if (arm,4) in perf: comparisons.append(dict(arm=arm,rows=ratios(perf['B2',4],perf[arm,4])))
        for omp in (1,2,8):
            if ('B2',omp) in cpus: cpu_comparisons.append(dict(omp=omp,rows=ratios(cpus['B2',4],cpus['B2',omp])))
    for arm in ARMS:
        for c in (1,4):
            if ('B2',c) in qrows and (arm,c) in qrows:
                try: qcompare.append(dict(arm=arm,c=c,**pair_quality(qrows['B2',c],qrows[arm,c])))
                except Exception as e: issues.append([f'quality_pair_{arm}_C{c}',repr(e)])
        if (arm,1) in qrows and (arm,4) in qrows:
            try: qcompare.append(dict(arm=arm,c='1_vs_4',**pair_quality(qrows[arm,1],qrows[arm,4])))
            except Exception as e: issues.append([f'batch_pair_{arm}',repr(e)])
    # Historical BF16 reference, separate from matched live B2.
    historical_quality=[]
    try:
        old=rows_jsonl(ROOT/QUAL/'Q0/requests.jsonl'); old=[r for r in old if r['split']!='warmup']
        assert sha(ROOT/QUAL/'Q0/requests.jsonl')=='50d5fdd0963f8a94bf8a243b652dfd6ecf8d1b360816f8154ce3250e072544bd'
        for (arm,c),rows in qrows.items(): historical_quality.append(dict(arm=arm,c=c,**pair_quality(old,rows)))
    except Exception as e: issues.append(['historical_bf16_pair',repr(e)])
    # Conservative selection: require both rounds and both quality cohorts, no accuracy drop >2 cases vs B2.
    for arm in ARMS:
        if set(perf.get((arm,4),{}))!={1,2}: continue
        qs=[x for x in qcompare if x['arm']==arm and x['c'] in (1,4)]
        if len(qs)!=2 or any(x[m]['net']<-2 for x in qs for m in ('exact','relaxed')): continue
        if not all((arm,r) in pressure for r in (1,2)): continue
        recommended.append(arm)
    # Never automatically change the deployed service or claim production certification.
    historical=None
    try:
        hp=ROOT/HIST/'hardware_analysis_recovered.json'
        assert sha(hp)==PIN[f'{HIST}/hardware_analysis_recovered.json']
        historical=load(hp)['coverage']
    except Exception as e: issues.append(['historical_telemetry',repr(e)])
    final=dict(historical_telemetry_coverage=historical,clock_mode_user_declared=clock_mode,states=states,issues=issues,hardware_comparisons=comparisons,cpu_comparisons=cpu_comparisons,quality_pairs=qcompare,historical_bf16_pairs=historical_quality,pressure=[dict(arm=a,round=r,rates=v) for (a,r),v in pressure.items()],telemetry=telemetry,eligible_for_review=recommended,slo=SLO,limitations=['Two service rounds, small closed-loop cohorts. CPU OMP=4 controls were run in the preceding hardware block, not interleaved with CPU sweeps.','Open-loop uses 20-second windows, 32 outstanding requests and client-side admission rejection; offered TTFT includes client delay.','SSE TPOT and content gaps are client-visible estimates, not exact token timings.','Clock mode is user declared; no lock mutation or lock-status assertion.','Wall and monotonic clock ratios are recorded; historical time mapping drift limits cross-period comparisons.','CPU thread peaks use raw sampled tick deltas; WSL exposes virtual rather than physical topology.','Quality threshold of two cases is an engineering screen, not non-inferiority evidence.','Pressure runs use OMP=4 for backend fairness; CPU tuning is a separate B2-only experiment.','A passing pressure job can include rejected/failed requests: these count against offered SLO.','Historical quality comparison is not automatically substituted for a missing new arm.'])
    save(work/'final_report.json',final)
    lines=['# Qwen3-VL final experiment report','',f'Clock mode (user declaration): {clock_mode}; GPU0 220 W / GPU1 200 W unchanged.','', '## Job ledger','', '| Job | Status | Detail |','|---|---|---|']
    for j in plan():
        st=states.get(j['id'],{}); lines.append(f"| {j['id']} | {st.get('status','NOT_RUN')} | {str(st.get('reason','')).replace('|','/').replace(chr(10),' ')[:180]} |")
    lines+=['','## Hardware and CPU comparisons (per round)','', '| Candidate | Round | Load | C | Throughput ratio | Wall-wave ratio | TTFT speedup | TPOT speedup |','|---|---:|---|---:|---:|---:|---:|---:|']
    for item in comparisons+cpu_comparisons:
        for r in item['rows']: lines.append(f"| {item.get('arm','OMP='+str(item.get('omp')))} | {r['round']} | {r['workload']} | {r['c']} | {r['throughput_ratio']:.4f} | {r['wall_throughput_ratio']:.4f} | {r['ttft_speedup']:.4f} | {r['tpot_speedup']:.4f} |")
    lines+=['','## Quality (new 64-case cohort)','', '| Arm | C | Exact | Relaxed |','|---|---:|---:|---:|']
    for (a,c),rows in qrows.items(): lines.append(f"| {a} | {c} | {sum(r['exact'] for r in rows)}/64 | {sum(r['relaxed'] for r in rows)}/64 |")
    lines+=['','## Open-loop SLO','', '| Arm | Round | Offered rps | Success | Rejected | Errors | SLO fraction | Window goodput | Cohort goodput |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (a,r),rates in pressure.items():
        for x in rates: lines.append(f"| {a} | {r} | {x['rate']} | {x['success']}/{x['offered']} | {x['rejected']} | {x['errors']} | {x['slo_fraction']:.3f} | {x['window_goodput']:.3f} | {x['cohort_goodput']:.3f} |")
    lines+=['','Eligible for manual deployment review: '+(', '.join(recommended) or 'none'),'','## Limitations']+['- '+x for x in final['limitations']]+['','## Audit issues']+['- '+str(x) for x in issues]
    (work/'final_report.md').write_text('\n'.join(lines)+'\n')
    print('REPORT_WRITTEN',work/'final_report.md',flush=True)
    return final

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--clock-mode',choices=('current','unlocked'),default='current'); ap.add_argument('--run-name',default='kernel01_final_auto_v1'); ap.add_argument('--retry-failed',action='store_true'); ap.add_argument('--preflight-only',action='store_true'); ap.add_argument('--worker',nargs=2,metavar=('DIR','JOB')); args=ap.parse_args()
    if args.worker:
        worker(Path(args.worker[0]),json.loads(args.worker[1])); return 0
    if not ROOT.is_dir(): raise RuntimeError('PERF_ROOT_MISSING '+str(ROOT))
    if not re.fullmatch(r'kernel01_final_auto_[A-Za-z0-9_-]+',args.run_name): raise RuntimeError('INVALID_RUN_NAME')
    work=ROOT/args.run_name; work.mkdir(exist_ok=True)
    # Shared lock across run names; held for the whole supervisor run.
    with (ROOT/'.kernel01_final_auto.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=work/'run_manifest.json'; expected=dict(clock_mode=args.clock_mode,script_sha256=sha(Path(__file__)),plan=plan(),slo=SLO)
        if manifest.exists():
            if load(manifest)!=expected: raise RuntimeError('RUN_MANIFEST_CHANGED: choose a new --run-name')
        else: save(manifest,expected)
        snapshot(work/f'preflight_{time.time_ns()}')
        pre={}
        for a in ARMS:
            try: verify(a); ast.parse((ROOT/PERF/'performance_lab.py').read_text()); pre[a]='PASS'
            except Exception as e: pre[a]=repr(e)
        try: ast.parse((ROOT/QUAL/'quality_lab.py').read_text()); pre['quality_source']='PASS'
        except Exception as e: pre['quality_source']=repr(e)
        try: safety(); pre['resources']='PASS'
        except Exception as e: pre['resources']=repr(e)
        save(work/'preflight.json',pre); print('PREFLIGHT',json.dumps(pre),flush=True)
        if args.preflight_only: return 0 if all(v=='PASS' for v in pre.values()) else 2
        state_path=work/'status.json'; states=load(state_path) if state_path.exists() else {}
        blocked=None
        for j in plan():
            ident=j['id']; d=work/ident; prev=states.get(ident,{})
            def mark(status,reason=''):
                states[ident]=dict(status=status,reason=reason,updated=now()); save(state_path,states); print(status,ident,reason,flush=True)
            if prev.get('status')=='PASS':
                try: valid_result(d,j); print('RESUME_PASS',ident,flush=True); continue
                except Exception as e:
                    mark('INVALID',repr(e))
                    if not args.retry_failed: continue
            if prev.get('status') in ('FAILED','INVALID') and not args.retry_failed:
                print('RESUME_SKIP_FAILED',ident,flush=True); continue
            if pre[j['arm']]!='PASS' or (j['kind']=='quality' and pre['quality_source']!='PASS'):
                mark('SKIPPED_DEPENDENCY','preflight failed'); continue
            if any(states.get(x,{}).get('status')!='PASS' for x in j['deps']):
                mark('SKIPPED_DEPENDENCY','one or more prerequisites not PASS'); continue
            if blocked:
                mark('BLOCKED_RESOURCE',blocked); continue
            try: safety()
            except Exception as e: blocked=repr(e); mark('BLOCKED_RESOURCE',blocked); continue
            if d.exists(): d.rename(work/(ident+'_archive_'+str(time.time_ns())))
            d.mkdir(); mark('RUNNING')
            env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            for k in ('HYBRID_BOOT_REQUIRED','E5L_ENFORCE'): env.pop(k,None)
            proc=None; error=None; interrupted=False
            try:
                with (d/'worker.log').open('w') as log:
                    proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(d),json.dumps(j)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    try:
                        rc=proc.wait(timeout=3600 if j['kind']=='pressure' else 2700)
                        if rc: error=f'WORKER_EXIT_{rc}'
                    except subprocess.TimeoutExpired: error='WORKER_TIMEOUT'
                    except KeyboardInterrupt: error='INTERRUPTED'; interrupted=True
            except Exception as e: error=repr(e)
            finally:
                if proc is not None:
                    group_cleanup(proc.pid)
                    try: proc.wait(10)
                    except subprocess.TimeoutExpired: error='OWNED_GROUP_NOT_EXITED'
            try: idle_retry()
            except Exception as e: blocked=repr(e); error=(error or '')+' '+blocked
            if error is None:
                try: valid_result(d,j); mark('PASS')
                except Exception as e: mark('FAILED',repr(e))
            else: mark('FAILED',error)
            if interrupted: report(work,states,args.clock_mode); return 130
            report(work,states,args.clock_mode)
        final=report(work,states,args.clock_mode)
        complete=all(states.get(j['id'],{}).get('status')=='PASS' for j in plan()) and not final['issues']
        print('FINAL_ALL_JOBS_PASS' if complete else 'FINAL_PARTIAL_REVIEW_REQUIRED',flush=True)
        print('WORK='+str(work),flush=True)
        return 0 if complete else 2

if __name__=='__main__':
    try: sys.exit(main())
    except Exception: traceback.print_exc(); sys.exit(1)
