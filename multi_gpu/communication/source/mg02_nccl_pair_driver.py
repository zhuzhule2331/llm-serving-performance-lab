#!/usr/bin/env python3
import csv, fcntl, hashlib, importlib.util, json, os, re, shutil, signal, subprocess, sys, tarfile, time, traceback
from pathlib import Path
ROOT, OUT = map(lambda p: Path(p).resolve(), sys.argv[1:3])
PARENT=ROOT/'results/mg02_project_queue_r2_resume_20261129_084540_lvzrpW'
SRC=PARENT/'NCCL_PAIR'; D=OUT/'NCCL_PAIR'
OLD_HASH='80bb7743c3e92bd6a8765a7690d52fc4f11ced46ee261c445ed25bccb5c99f2b'
LIB=Path.home()/'llm/.venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2'
LIB_HASH='19d9851b65feef08fb78280ffc0d3e9067d23bc1c637e4c93e3a6dd6e20b06e6'
SIZES=(8192,32768,262144,1048576); CASES={(b,n) for b in SIZES for n in (1,16)}
EXPECTED={(c,r,1-r) for c in range(4) for r in (0,1)}

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,s):
    t=p.with_name(p.name+'.tmp');t.write_text(s);t.replace(p)
def state(s,current=None,reason=''):
    atomic(OUT/'state.json',json.dumps(dict(state=s,current=current,pid=os.getpid(),reason=reason,updated=time.strftime('%F %T')),indent=2)+'\n')
def check_manifest(d, filename='artifact_sha256.txt'):
    # Reject absolute/out-of-tree paths before invoking sha256sum.
    for l in (d/filename).read_text().splitlines():
        h,n=l.split('  ',1);p=Path(n)
        assert re.fullmatch('[0-9a-f]{64}',h) and not p.is_absolute() and (d/p).resolve().is_relative_to(d.resolve()),l
    subprocess.run(['sha256sum','-c',filename],cwd=d,check=True,timeout=120)
def parse_transport(text):
    pat=r'Channel\s+(\d+)\s*:\s*(\d+)\[\d+\]\s*->\s*(\d+)\[\d+\]\s*via\s+(\S+)'
    rows=re.findall(pat,text)
    links={tuple(map(int,x[:3])) for x in rows if x[3]=='SHM/direct/direct'}
    other=[x for x in rows if x[3]!='SHM/direct/direct']
    return dict(raw_links=[list(x) for x in sorted(set(rows))],links=[list(x) for x in sorted(links)],other_links=other,all_8=links==EXPECTED and not other and 'via NET/' not in text)
def validate_block(bd, ref, cfg):
    assert digest(bd/'custom')==digest(ref/'custom'),'BINARY_MISMATCH'
    assert 'PROJECT_BLOCK_PASS' in (bd/'controller.log').read_text()
    env=json.loads((bd/'nccl_env.json').read_text()); assert env==cfg,'NCCL_ENV_MISMATCH'
    logs=[]
    for rank in (0,1):
        t=(bd/f'rank{rank}.log').read_text();logs.append(t)
        assert f'NCCL_INIT_PASS rank={rank} version=22907' in t
        assert f'DONE rank={rank} barriers=10241' in t
        assert sum(l.startswith('INPUT_PASS ') for l in t.splitlines())==52
        assert sum(l.startswith('STRESS_PASS ') for l in t.splitlines())==52
        assert sum(l.startswith('SAMPLE ') for l in t.splitlines())==1600
        assert not re.search(r'(?m)^(INPUT_MISMATCH|REDUCE_MISMATCH|CHECK_FAIL)',t)
        cases=[tuple(map(int,x)) for x in re.findall(r'^BENCH_CASE_PASS (\d+) (\d+) (\d+)$',t,re.M)]
        assert len(cases)==8 and set(cases)=={(rank,b,n) for b,n in CASES}
    transport=parse_transport('\n'.join(logs));atomic(bd/'transport.json',json.dumps(transport,indent=2)+'\n')
    assert transport['all_8'],('SHM_DIRECT_LINKS_UNVERIFIED',transport)
    print('BLOCK_VALIDATED',bd.name,flush=True)

def main():
    assert (PARENT/'DONE').read_text().strip()=='COMPLETE_WITH_FAILURES'
    states={r['task']:r for r in csv.DictReader((PARENT/'tasks.csv').open())}
    assert states['JOINT_V2']['state']==states['ENDURANCE_V2']['state']=='PASS'
    assert states['NCCL_PAIR']['state']=='FAILED' and 'SHM_DIRECT_LINKS_UNVERIFIED' in states['NCCL_PAIR']['reason']
    assert digest(PARENT/'queue.py')==OLD_HASH,'PARENT_QUEUE_HASH_MISMATCH'
    for name in ('JOINT_V2','ENDURANCE_V2','NCCL_PAIR'):check_manifest(PARENT/name)
    expected_policy={f'{b}:{n}':[int(n==16),int(n==16),0,0] for b,n in CASES}
    assert json.loads((PARENT/'accepted_policy.json').read_text())==expected_policy
    for task in ('JOINT_V2','ENDURANCE_V2'):
        rows=list(csv.DictReader((PARENT/task/'summary.csv').open()))
        assert len(rows)==8 and {(int(r['bytes']),int(r['steps'])) for r in rows if int(r['candidate'])}=={(b,16) for b in SIZES}
    cfg=json.loads((SRC/'config.json').read_text())
    assert cfg['name']=='NCCL_PAIR' and cfg['reps']==100 and cfg['blocks']==3 and cfg['barriers']==10241
    assert cfg['cases']=={k:[v,[0,0,0,1]] for k,v in expected_policy.items()}
    assert digest(LIB)==LIB_HASH
    # Reuse exact audited executable, controller, and original statistical implementation.
    shutil.copy2(PARENT/'queue.py',OUT/'previous_queue.py')
    spec=importlib.util.spec_from_file_location('previous_queue',OUT/'previous_queue.py'); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    assert m.LIB_HASH==LIB_HASH and m.LIB==LIB
    D.mkdir()
    for name in ('custom','custom.cu','watch.py','config.json','source_sha256.txt','ldd.txt','build.log','custom.sass'):
        if (SRC/name).exists():shutil.copy2(SRC/name,D/name)
    check_manifest(D,'source_sha256.txt')
    assert digest(D/'custom')==digest(SRC/'block1/custom')
    ldd=subprocess.check_output(['ldd',str(D/'custom')],text=True,timeout=15)
    assert 'not found' not in ldd and str(LIB) in ldd and 'libtorch' not in ldd
    (D/'ldd_current.txt').write_text(ldd)
    shutil.copy2(PARENT/'accepted_policy.json',OUT/'accepted_policy.json')
    atomic(OUT/'parent.path',str(PARENT)+'\n')
    shutil.copytree(SRC/'block1',D/'block1')
    (D/'block1/transport.json').rename(D/'block1/transport_original.json')
    validate_block(D/'block1',D,m.NCCL_ENV)
    # Full per-sample audit of inherited block before any GPU work (only writes to new directory).
    m.audit(D,'NCCL_PAIR',100,1)
    for name in ('raw.csv','summary.csv','block_summary.csv'):(D/name).rename(D/('inherited_'+name))
    print('INHERITED_BLOCK1_PASS',flush=True)
    for k in (2,3):
        if (OUT/'STOP_REQUEST').exists():raise InterruptedError('STOP_REQUEST')
        state('RUNNING',f'NCCL_PAIR_BLOCK{k}')
        bd=D/f'block{k}';bd.mkdir();exe=bd/'custom';shutil.copy2(D/'custom',exe)
        assert digest(LIB)==LIB_HASH
        m.command([sys.executable,'-u',D/'watch.py',bd],D,bd/'controller.log',1200,exe)
        validate_block(bd,D,m.NCCL_ENV)
    assert digest(LIB)==LIB_HASH
    rows=m.audit(D,'NCCL_PAIR',100,3)
    assert len(rows)==8
    print('BASE=Custom; TEST=Native NCCL; speedup=Custom/NCCL; candidate=1 means NCCL meets speedup gate',flush=True)
    print((D/'summary.csv').read_text(),flush=True)
    print('NCCL_PAIR_R1_PASS samples=9600 blocks=3',flush=True)

if __name__=='__main__':
    final='COMPLETE';reason='';lock=(ROOT/'results/.mg02_project_queue.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        final='STOPPED';reason='ANOTHER_QUEUE_RUNNING'
    else:
        atomic(ROOT/'results/mg02_nccl_pair_r1_latest.path',str(OUT)+'\n')
        state('RUNNING','PREFLIGHT')
        def interrupted(sig,frame):raise InterruptedError(f'SIGNAL_{sig}')
        signal.signal(signal.SIGTERM,interrupted)
        try:main()
        except Exception as e:
            final='STOPPED' if isinstance(e,InterruptedError) or (OUT/'STOP_REQUEST').exists() else 'COMPLETE_WITH_FAILURES';reason=str(e)
            (OUT/'error.txt').write_text(traceback.format_exc());traceback.print_exc()
        finally:
            if D.exists():
                names=[p for p in sorted(D.rglob('*')) if p.is_file() and p.name!='artifact_sha256.txt']
                atomic(D/'artifact_sha256.txt',''.join(f'{digest(p)}  {p.relative_to(D)}\n' for p in names))
    state(final,reason=reason)
    try:
        with tarfile.open(str(OUT)+'.tar.gz','w:gz') as t:t.add(OUT,arcname=OUT.name)
        atomic(OUT/'archive.path',str(OUT)+'.tar.gz\n')
    except Exception:
        (OUT/'archive_error.txt').write_text(traceback.format_exc());final='COMPLETE_WITH_FAILURES';state(final,reason='ARCHIVE_ERROR')
    atomic(OUT/'DONE',final+'\n');lock.close();print('QUEUE_FINISHED',final,OUT,flush=True)
    sys.exit(0 if final=='COMPLETE' else 1)
