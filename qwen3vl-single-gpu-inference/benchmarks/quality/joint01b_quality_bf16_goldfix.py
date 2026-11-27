#!/usr/bin/env python3
"""Freeze ChartQA cohort and collect real BF16 reference; no historical GPU reruns."""
import argparse, ast, base64, fcntl, hashlib, http.client, json, os, random, re
import signal, subprocess, time, traceback, unicodedata
from datetime import datetime
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'joint01b_quality_workspace'
VAL = ROOT / 'exp087e4b_filtered_val_20261122_143139'
MANIFEST_SHA = '1d6f0a58c6a320d535f477ad668627dde37a6e34cc1d12c1ea14286ac6e043f0'
HOLDOUT_SHA = '03228508871fcde356f8fea6873a687a8b9f6d9bec1489f42d3badd8aa659d52'
HARNESS_SHA = '1dd775e62172bd15a46c12a10683bd385781ff070b5b9c6c5fa9db3df2264a74'
GPU0 = 'GPU-REPLACE_WITH_LOCAL_UUID'
FROZEN = WORK / 'frozen_cases.json'
SEED = 20261124
SUFFIX = '\nAnswer the question using the chart. Give only the short answer, without explanation.'
LABEL_KEYS = ('gold', 'answer', 'answers', 'label', 'labels', 'gt_answer', 'gt_answers', 'ground_truth', 'target', 'expected_answer', 'reference_answer', 'reference_answers', 'gt')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def normalize(s):
    return ' '.join(unicodedata.normalize('NFKC', str(s)).casefold().split())


def numeric(s):
    s = normalize(s)
    if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+|\d{1,3}(?:,\d{3})+(?:\.\d*)?)\s*%?', s):
        return None
    percent = s.endswith('%')
    n = Decimal(s.removesuffix('%').strip().replace(',', ''))
    return n / 100 if percent else n


def score(pred, answers):
    exact = any(normalize(pred) == normalize(a) for a in answers)
    p = numeric(pred)
    relaxed = exact
    for a in answers:
        g = numeric(a)
        if p is not None and g is not None:
            relaxed |= abs(p - g) <= abs(g) * Decimal('0.05')
    return bool(exact), bool(relaxed)


def labels(case):
    candidates = []
    for key in LABEL_KEYS:
        if key not in case or case[key] is None:
            continue
        v = case[key]
        values = v if isinstance(v, list) else [v]
        if values and all(type(x) in (str, int, float) and normalize(x) for x in values):
            candidates.append((key, [str(x) for x in values]))
    assert candidates, ('ANSWER_SCHEMA_UNKNOWN', case.get('id'), sorted(case))
    canonical = {normalize(x) for x in candidates[0][1]}
    assert all({normalize(x) for x in v} == canonical for _, v in candidates), ('AMBIGUOUS_ANSWERS', case.get('id'), [k for k,_ in candidates])
    return candidates[0]


def question(case):
    for key in ('question', 'query', 'text', 'prompt'):
        if isinstance(case.get(key), str) and case[key].strip():
            return case[key]
    raise ValueError(('QUESTION_UNKNOWN', case.get('id')))


def freeze():
    import exp087e5i_proxy_warmup as e5i
    assert sha(VAL / 'manifest.json') == MANIFEST_SHA == e5i.MANIFEST_SHA
    holdout = ROOT / 'exp087e5o_holdout_v1.json'
    assert sha(holdout) == HOLDOUT_SHA
    assert sha(e5i.E5D_PATH) == e5i.E5D_SHA
    profiles = json.loads(e5i.E5D_PATH.read_text())['profile_candidates']
    excluded = set(map(str, list(e5i.IDS) + list(e5i.WARMUP_IDS) + list(profiles['slow_candidates']) + list(profiles['fast_candidates'])))
    for g in json.loads(holdout.read_text())['groups']:
        excluded.update(map(str, g['measured_ids'] + g['warmup_ids']))
    cases = e5i.e4c.validate_manifest(VAL)['cases']
    assert len(cases) == 1918
    assert len({str(c['id']) for c in cases}) == len(cases)
    excluded_hashes = {str(c['image_sha256']) for c in cases if str(c['id']) in excluded}
    pool = sorted((c for c in cases if str(c['id']) not in excluded and str(c['image_sha256']) not in excluded_hashes), key=lambda c: (len(question(c)), str(c['id'])))
    used = set(excluded_hashes)
    picked = []
    for q in range(4):
        part = pool[q*len(pool)//4:(q+1)*len(pool)//4]
        random.Random(SEED + q).shuffle(part)
        n = 0
        for c in part:
            h = str(c['image_sha256'])
            if h in used:
                continue
            path = (VAL / c['image_path']).resolve()
            assert path.is_relative_to(VAL.resolve()) and path.is_file()
            assert sha(path) == h
            assert path.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
            key, answers = labels(c)
            picked.append({'id': str(c['id']), 'quartile': q+1, 'split': 'warmup' if n == 0 else 'measured', 'image_path': str(c['image_path']), 'image_sha256': h, 'question': question(c), 'answer_field': key, 'answers': answers})
            used.add(h)
            n += 1
            if n == 17:
                break
        assert n == 17, ('INSUFFICIENT_DISTINCT_IMAGES', q)
    report = {'manifest_sha256': MANIFEST_SHA, 'holdout_sha256': HOLDOUT_SHA, 'seed': SEED, 'excluded_known_ids': len(excluded), 'prompt_suffix': SUFFIX, 'max_tokens': 64, 'temperature': 0, 'ignore_eos': False, 'scoring': 'NFKC casefold whitespace exact; strict decimal/percent relative tolerance 5%, zero exact; truncated answers not credited', 'cases': picked}
    assert len(picked) == 68
    if FROZEN.exists():
        assert json.loads(FROZEN.read_text()) == report, 'FROZEN_COHORT_CHANGED'
    else:
        dump(FROZEN, report)
    print('JOINT01B_FREEZE_PASS', 'measured=64 warmup=4 distinct_images=68', 'sha256='+sha(FROZEN), flush=True)
    print('ANSWER_FIELDS', sorted({c['answer_field'] for c in picked}), flush=True)
    return report


def extract_adapter():
    # Only definitions needed to reuse the historical launch builder and release verifier.
    out = []
    names = ('make_launch', 'verify_released_layers')
    seen = set()
    for p in sorted(ROOT.glob('exp087*.py')):
        source = p.read_text(encoding='utf-8')
        if not any('def '+name+'(' in source for name in names):
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                body = ast.get_source_segment(source, node)
                if body not in seen:
                    seen.add(body)
                    out.append(f'===== {p.name} sha256={sha(p)} =====\n{body}\n')
    for name in ('exp087e5s_cache_trace_run.py', 'exp087e5i_proxy_warmup.py'):
        p = ROOT / name
        source = p.read_text(encoding='utf-8')
        for node in ast.parse(source).body:
            if not isinstance(node, ast.FunctionDef):
                continue
            body = ast.get_source_segment(source, node)
            if node.name == 'main' or (node.name != 'round_run' and re.search(r'\bb1\b', body) and re.search(r'\bpipeline\b', body) and 'return' in body):
                out.append(f'===== {name} sha256={sha(p)} =====\n{body}\n')
    path = WORK / 'w8_launch_adapter.txt'
    content = '\n'.join(out)
    if path.exists():
        assert path.read_text() == content, 'ADAPTER_SOURCE_CHANGED'
    else:
        path.write_text(content, encoding='utf-8')
    print('JOINT01B_W8_ADAPTER_EVIDENCE', path, 'sha256='+sha(path), flush=True)


def port_free():
    p = subprocess.run(['ss', '-H', '-ltn', 'sport = :8017'], capture_output=True, text=True, timeout=5, check=True)
    return not p.stdout.strip()


def launch_bf16(lab, phase, deadline):
    lab.strict_gpu0_idle(samples=3, pause=1)
    version = lab.version_guard()
    lab.CONFIGS['OPEN'] = (True, 2048)
    cmd = lab.command_for('OPEN', version['vllm_exe'])
    assert '--renderer-num-workers' not in cmd
    cmd += ['--renderer-num-workers', '1', '--limit-mm-per-prompt', '{"image":1,"video":0}']
    env = {k:v for k,v in os.environ.items() if not (k.startswith(('VLLM_', 'MLP_W8', 'E5K_', 'E5L_', 'TRITON_')) or k in ('PYTHONPATH', 'CUDA_VISIBLE_DEVICES'))}
    settings = {'CUDA_VISIBLE_DEVICES': GPU0, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'VLLM_WORKER_MULTIPROC_METHOD': 'spawn', 'PYTHONUNBUFFERED': '1', 'VLLM_USE_V2_MODEL_RUNNER': '1', 'VLLM_WSL2_ENABLE_PIN_MEMORY': '1', 'VLLM_PLUGINS': '', 'TRITON_CACHE_DIR': str(phase/'triton_cache')}
    env.update(settings)
    dump(phase/'launch.json', {'cmd': cmd, 'env': settings, 'version': version, 'variant': 'BF16'})
    f = (phase/'server.log').open('w', encoding='utf-8', buffering=1)
    try:
        proc = subprocess.Popen(cmd, env=env, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    except BaseException:
        f.close()
        raise
    lab.CURRENT_CHILD = (proc, f)
    end = min(deadline, time.monotonic()+240)
    while time.monotonic() < end:
        lab.check_stop(deadline)
        assert proc.poll() is None, ('SERVER_EXIT', proc.returncode)
        if lab.healthcheck():
            log = (phase/'server.log').read_text(errors='replace')
            assert 'Graph capturing finished' in log and 'FULL_DECODE_ONLY' in log
            assert '[E5K-RUNTIME]' not in log and '[E5L-BOOT]' not in log
            print('JOINT01B_BF16_READY', proc.pid, flush=True)
            return
        time.sleep(2)
    raise TimeoutError('SERVER_STARTUP_TIMEOUT')


def request(lab, c, deadline):
    lab.check_stop(deadline)
    path = (VAL / c['image_path']).resolve()
    assert path.is_relative_to(VAL.resolve()) and sha(path) == c['image_sha256']
    image = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')
    payload = {'model': lab.NAME, 'messages': [{'role':'user', 'content':[{'type':'text','text':c['question']+SUFFIX},{'type':'image_url','image_url':{'url':image}}]}], 'temperature':0, 'seed':SEED, 'max_tokens':64, 'ignore_eos':False, 'stream':False}
    wire = json.dumps(payload, ensure_ascii=False).encode()
    row = {'id':c['id'], 'split':c['split'], 'image_sha256':c['image_sha256'], 'answers':c['answers'], 'payload_sha256':hashlib.sha256(wire).hexdigest(), 'variant':'BF16', 'error':None}
    start = time.monotonic()
    conn = http.client.HTTPConnection('127.0.0.1', lab.PORT, timeout=max(0.1,min(45,deadline-start)))
    try:
        conn.request('POST','/v1/chat/completions',body=wire,headers={'Content-Type':'application/json'})
        resp = conn.getresponse()
        row['http_status'] = resp.status
        body = resp.read(2_000_001)
        assert len(body) <= 2_000_000 and resp.status == 200, ('HTTP', resp.status, body[:300])
        data = json.loads(body)
        assert len(data['choices']) == 1
        choice = data['choices'][0]
        text = choice['message']['content']
        finish = choice['finish_reason']
        usage = data['usage']
        assert isinstance(text,str) and finish in ('stop','length')
        assert type(usage['completion_tokens']) is int and 0 <= usage['completion_tokens'] <= 64
        assert type(usage['prompt_tokens']) is int and usage['prompt_tokens'] > 0
        exact, relaxed = score(text, c['answers'])
        row.update(answer=text, finish_reason=finish, usage=usage, truncated=finish=='length', exact=exact and finish=='stop', relaxed=relaxed and finish=='stop', raw_exact=exact, raw_relaxed=relaxed)
    except Exception as exc:
        row.update(error=repr(exc), exact=False, relaxed=False)
    finally:
        conn.close()
    row['elapsed_ms'] = round((time.monotonic()-start)*1000,3)
    return row


def run_bf16(plan):
    assert sha(ROOT/'sched04b_unattended_matrix.py') == HARNESS_SHA
    import sched04b_unattended_matrix as lab
    assert lab.GPU0_UUID == GPU0 and lab.PORT == 8017
    lab.port_free = port_free
    lab.STOP_REQUESTED = False
    signal.signal(signal.SIGINT, lab.mark_signal)
    signal.signal(signal.SIGTERM, lab.mark_signal)
    out = WORK / ('bf16_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + str(os.getpid()))
    out.mkdir()
    phase = out/'server'; phase.mkdir()
    status = {'stage':'RUNNING', 'variant':'BF16','frozen_sha256':sha(FROZEN),'expected_measured':64}
    dump(out/'status.json',status)
    print('JOINT01B_BF16_OUTPUT',out,flush=True)
    rows = []
    deadline = time.monotonic()+20*60
    try:
        launch_bf16(lab,phase,deadline)
        with (out/'requests.jsonl').open('x',encoding='utf-8',buffering=1) as fp:
            for c in sorted(plan['cases'], key=lambda x: x['split'] != 'warmup'):
                row = request(lab,c,deadline)
                fp.write(json.dumps(row,ensure_ascii=False)+'\n'); fp.flush()
                rows.append(row)
                assert row['error'] is None, ('REQUEST_ERROR',row['id'],row['error'])
                if len(rows)%8==0 or len(rows)==68:
                    print('JOINT01B_BF16_PROGRESS',len(rows),'/',68,flush=True)
        measured = [r for r in rows if r['split']=='measured']
        assert len(measured)==64 and len({r['id'] for r in measured})==64
        summary = {'variant':'BF16','measured':64,'exact':sum(r['exact'] for r in measured),'relaxed':sum(r['relaxed'] for r in measured),'truncated':sum(r['truncated'] for r in measured),'errors':0,'frozen_sha256':sha(FROZEN),'requests_sha256':sha(out/'requests.jsonl')}
        dump(out/'summary.json',summary)
        print('JOINT01B_BF16_SUMMARY',json.dumps(summary),flush=True)
        status['stage']='COMPLETE_REVIEW_REQUIRED'
    except BaseException as exc:
        status.update(stage='FAILED_REVIEW_REQUIRED',error=repr(exc),traceback=traceback.format_exc())
        print('JOINT01B_BF16_FAIL',repr(exc),flush=True)
    finally:
        if lab.CURRENT_CHILD is not None:
            try: lab.owned_shutdown(*lab.CURRENT_CHILD)
            except BaseException as exc: status.update(stage='CLEANUP_REVIEW_REQUIRED',cleanup_error=repr(exc))
        status['port_released']=port_free()
        if not status['port_released']: status['stage']='CLEANUP_REVIEW_REQUIRED'
        status['recorded_requests']=len(rows)
        dump(out/'status.json',status)
    print('JOINT01B_BF16_FINAL',status['stage'],flush=True)
    return 0 if status['stage']=='COMPLETE_REVIEW_REQUIRED' else 2


def main():
    p=argparse.ArgumentParser()
    m=p.add_mutually_exclusive_group(required=True)
    for flag in ('--selftest','--prepare','--run-bf16'): m.add_argument(flag,action='store_true')
    p.add_argument('--gpu0-is-mine',action='store_true')
    a=p.parse_args()
    if a.selftest:
        assert score('  BLUE ',['blue'])==(True,True)
        assert score('104',['100'])==(False,True)
        assert score('106',['100'])==(False,False)
        assert score('0.5',['50%'])==(False,True)
        assert score('0.01',['0'])==(False,False)
        assert score('1,000',['1000'])==(False,True)
        assert score('answer: 100',['100'])==(False,False)
        assert labels({'answer':'a','answers':['a']})==('answer',['a'])
        assert labels({'gold':'100'})==('gold',['100'])
        assert labels({'gold':['blue','red']})==('gold',['blue','red'])
        assert labels({'gold':0})==('gold',['0'])
        print('JOINT01B_CPU_SELFTEST_PASS'); return 0
    WORK.mkdir(exist_ok=True)
    with (WORK/'.joint01b.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=freeze()
        if a.prepare:
            extract_adapter(); return 0
        assert a.gpu0_is_mine
        assert (WORK/'w8_launch_adapter.txt').is_file(), 'RUN_PREPARE_FIRST'
        return run_bf16(plan)

if __name__=='__main__':
    raise SystemExit(main())
