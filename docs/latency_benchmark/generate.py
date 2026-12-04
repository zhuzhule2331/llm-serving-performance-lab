#!/usr/bin/env python3
"""Publish derived latency views from the frozen repository aggregates. CPU only."""
from __future__ import annotations
import argparse, csv, hashlib, html, io, json, math, os, re, statistics, subprocess, sys
from pathlib import Path

S = 'qwen3vl-single-gpu-inference'
M = 'multi_gpu'
D = 'docs/latency_benchmark'
# Git blob SHA-1, as returned by GitHub Contents API (2026-12-04).
SOURCES = {
 'closed': (S+'/results/serving/closed_loop.csv','9811e125129e5baca6452ad9dd0a2aa876a34a9b',40),
 'phases': (S+'/results/serving/closed_loop_phases.csv','51debfe29ac9a53049acb7c0d7869dae8d69e01c',80),
 'final': (S+'/results/serving/final_fixed_concurrency.csv','4e262d09169f0bf2cc6811a43652addc123a2616',60),
 'open': (S+'/results/serving/open_loop.csv','52a125d4831032b7a2b7aa315ed1ec3a8476ccbc',18),
 'joint': (S+'/results/serving/joint02.csv','b7f53657fd4e9c4bc16ae2789c244c55ccf003b5',16),
 'r6': (M+'/data/r6_matrix.csv','b9fb23c6ba1df86c1414cffd88e5ca0f3767c7f4',220),
 'r7': (M+'/data/r7_saturation_matrix.csv','6c4997a5e1841f002e053bac9bc3bec6e0a02f12',192),
 'gate': (M+'/data/r6_pure_w8_gate.csv','26acd872d7f31b16411b53692fa6720a8f2218b9',20),
 'r7cmp': (M+'/data/r7_comparison.csv','659341e9ee8c836172107cbb5575a20acd9fbfc2',184),
 'exp08': ('results/exp08_condition_summary.csv','7914d8b3921b7ae78a329addd193c57c1978db28',12),
 'exp11': ('results/exp11_cell_summary.csv','d5715bd4dfa663c1c647a7f60a01fcb95a671673',9),
 'vec4': ('int8-lm-head/vec4/serving/results.csv','138dd80a4f662a8499af4fda3bf95c168fcf6468',32),
 'abba': ('int8-lm-head/artifacts/profiling/graph_abba_20261018_180248/results.csv','f8d6864132b1f08d13d266c160b12f78822e4b76',48),
 'baab': ('int8-lm-head/artifacts/profiling/graph_baab_20261018_184013/results.csv','e91f914415c8f9e433fa1f288ba2fb13a701f69a',48),
}
PROTOCOLS = {S+'/docs/benchmark_protocol.md':'25cf9e58483462957d5ef7562435d39c07de9195',M+'/docs/benchmark_methodology.md':'44c3bb8813e66270c56e218a6c25359b611247e9'}
BEGIN='<!-- LATENCY_BENCHMARK_BEGIN -->'; END='<!-- LATENCY_BENCHMARK_END -->'
S_MET=['ttft_ms_p50','ttft_ms_p95','tpot_ms_p50','tpot_ms_p95','e2e_ms_p50','e2e_ms_p95','output_tok_s']
M_MET=['ttft_p50','ttft_p95','tpot_p50','tpot_p95','e2e_p50','e2e_p95','output_tps']
MET_LABEL=['TTFT P50 (ms)','TTFT P95 (ms)','TPOT P50 (ms/tok)','TPOT P95 (ms/tok)','E2E P50 (ms)','E2E P95 (ms)','Output tok/s']
# Frozen protocol completion length. The R6/R7 aggregate CSVs store prompt totals but no
# completion column; multi_gpu/docs/benchmark_methodology.md fixes usage.completion_tokens
# to exactly 32 for every performance request.
R6_OUT=32
R7_OUT=32

def fail(msg): raise RuntimeError(msg)
def git(root,*args): return subprocess.check_output(['git','-C',str(root),*args],stderr=subprocess.STDOUT)
def blob(b): return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def sha256(b): return hashlib.sha256(b).hexdigest()
def checked_file(root,path,expected):
    p=root/path
    if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root): fail('Missing/unsafe source: '+path)
    b=git(root,'show','HEAD:'+path)
    if blob(b)!=expected: fail(f'Source version mismatch: {path}: expected {expected}, got {blob(b)}')
    local=p.read_bytes()
    if local!=b and local.replace(b'\r\n',b'\n')!=b.replace(b'\r\n',b'\n'): fail('Working source differs from HEAD: '+path)
    return b

def load(root):
    data={}; meta={}
    for key,(path,expected,n) in SOURCES.items():
        b=checked_file(root,path,expected)
        rd=csv.DictReader(io.StringIO(b.decode('utf-8-sig'),newline=''),strict=True)
        rows=list(rd)
        if len(rows)!=n or len(set(rd.fieldnames or []))!=len(rd.fieldnames or []) or any(None in r or None in r.values() for r in rows): fail('CSV shape mismatch: '+path)
        data[key]=rows; meta[path]={'git_blob_sha1':expected,'sha256':sha256(b),'rows':n}
    for path,expected in PROTOCOLS.items():
        b=checked_file(root,path,expected);meta[path]={'git_blob_sha1':expected,'sha256':sha256(b)}
    return data,meta

def select(rows,**kwargs):
    hits=[r for r in rows if all(r.get(k)==str(v) for k,v in kwargs.items())]
    if len(hits)!=1: fail(f'Expected one row, found {len(hits)}: {kwargs}')
    return hits[0]

def f(v,d=2):
    x=float(v)
    if not math.isfinite(x): fail('nonfinite metric')
    return f'{x:.{d}f}'
def delta(a,b): return f'{(float(b)/float(a)-1)*100:+.1f}%'
def cell(v): return str(v).replace('|','\\|').replace('\n',' ')
def table(headers,rows):
    return '| '+' | '.join(map(cell,headers))+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(cell,r))+' |\n' for r in rows)+'\n'
def pathlink(src,target,label=None): return '['+(label or Path(target).name)+']('+os.path.relpath(target,Path(src).parent).replace(os.sep,'/')+')'
def source(src,key): return pathlink(src,SOURCES[key][0],key+' CSV')
def metricrow(r,keys): return [f(r[k]) for k in keys]
def rawtable(rows,ids,metrics,labels=None): return table(ids+(labels or metrics),([r[k] for k in ids]+metricrow(r,metrics) for r in rows))
def pairrow(label,a,b,keys): return [label]+[f(a[k],3 if k in ('output_tok_s',) else 2)+' → '+f(b[k],3 if k in ('output_tok_s',) else 2) for k in keys]
def getpairs(d):
    sp=[]
    for w,c in [('TEXT',1),('TEXT',4),('TEXT',8),('IMAGE',1),('IMAGE',4)]:
        sp.append((w+' C'+str(c),select(d['closed'],experiment='09C2',arm='B1',workload=w,concurrency=c),select(d['closed'],experiment='09C2',arm='B2',workload=w,concurrency=c)))
    tp=[]
    for w in ['text','long','image','mixed']:
        for c in [1,2,4,8,16]:
            tp.append((w+' C'+str(c),select(d['r6'],task='TP2_G16',workload=w,concurrency=c),select(d['r6'],task='TP2_W8_LOCAL_G16',workload=w,concurrency=c)))
    dp=[]
    for w in ['sat_text','sat_long','sat_image','sat_mixed']:
        for c in [16,32,64,128]:
            dp.append((w+' C'+str(c),select(d['r7'],task='DP2_W8_RR_SAT_G32',workload=w,concurrency=c),select(d['r7'],task='DP2_W8_COST_SAT_G32',workload=w,concurrency=c)))
    return sp,tp,dp

def pairtable(pairs,keys): return table(['Workload / concurrency']+MET_LABEL,[pairrow(label,a,b,keys) for label,a,b in pairs])

def svg_panels(title,subtitle,pairs,keys,labels,legend):
    # P50/P95 and throughput are distinct panels, with zero-based axes.
    W=1080; H=410; panelw=340; top=104; chart_h=218; colors=['#52677f','#087f8c']; s=[]
    def t(x,y,txt,size=13,weight='400',anchor='start',fill='#20354a'):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{html.escape(str(txt))}</text>')
    def rect(x,y,w,h,c,rx=0): s.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" fill="{c}"/>')
    s.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img"><title>{html.escape(title)}</title><g font-family="Arial, sans-serif">')
    rect(0,0,W,H,'#ffffff',12);t(22,32,title,23,'700');t(22,56,subtitle,13)
    for i,(c,l) in enumerate(zip(colors,legend)):rect(22+220*i,69,15,12,c,2);t(43+220*i,80,l,12)
    for i,(key,label) in enumerate(zip(keys,labels)):
        left=22+i*352; x0=left+50; width=panelw-64; bottom=top+chart_h+32
        vals=[float(r[key]) for _,a,b in pairs for r in (a,b)]; ymax=max(vals)*1.18
        t(left,top+10,label,16,'700')
        for j in range(5):
            y=bottom-chart_h*j/4
            s.append(f'<path d="M{x0} {y:.2f} H{x0+width}" stroke="#e1e7ec" stroke-width="1"/>');t(x0-6,y+4,f'{ymax*j/4:.0f}',10,anchor='end')
        gw=width/len(pairs); bw=min(28,gw*.32)
        for j,(lab,a,b) in enumerate(pairs):
            cx=x0+(j+.5)*gw
            for k,r in enumerate((a,b)):
                v=float(r[key]); bh=v/ymax*chart_h; xx=cx+(-bw-2 if k==0 else 2)
                rect(xx,bottom-bh,bw,bh,colors[k],2)
            t(cx,bottom+16,lab.replace('TEXT ','T ').replace('IMAGE ','I ').replace('text ','').replace('sat_mixed ',''),10,anchor='middle')
    t(22,H-13,'Historical aggregate measurements; P95 is descriptive. See protocol and full tables.',11,fill='#536579')
    s.append('</g></svg>\n');return ''.join(s)


def wl_tables(d):
    """Workload characterization from the three pinned aggregate CSVs only.
    Execution columns sum every formal request in the aggregate table. Frozen-pool columns
    count each frozen workload pool once; no cross-pool Sample-ID de-duplication is done.
    Per-round, gate and comparison tables are derived subsets and must never be added again."""
    closed=[]
    for e in ['09C2','09C3']:
        for w in ['TEXT','IMAGE']:
            rows=[r for r in d['closed'] if r['experiment']==e and r['workload']==w]
            if not rows: fail('Missing closed-loop workload: '+e+' '+w)
            req=sum(int(r['requests']) for r in rows)
            pt=sum(int(r['prompt_tokens_total']) for r in rows)
            ct=sum(int(r['output_tokens_total']) for r in rows)
            closed.append(dict(exp=e,load=w,arms=str(len({r['arm'] for r in rows})),req=req,pt=pt,ct=ct,
                avg_in=pt/req,avg_out=ct/req,
                pmin=min(int(r['prompt_tokens_min']) for r in rows),pmax=max(int(r['prompt_tokens_max']) for r in rows),
                omin=min(int(r['output_tokens_min']) for r in rows),omax=max(int(r['output_tokens_max']) for r in rows)))
    closed_tot={}
    for e in ['09C2','09C3']:
        closed_tot[e]={k:sum(x[k] for x in closed if x['exp']==e) for k in ('req','pt','ct')}
    closed_tot['ALL']={k:sum(v[k] for v in closed_tot.values()) for k in ('req','pt','ct')}
    r6=[]
    for w in ['text','long','image','mixed']:
        rows=[r for r in d['r6'] if r['workload']==w]
        if len({(r['prompt_tokens'],r['requests']) for r in rows})!=1: fail('R6 pool not constant: '+w)
        req=sum(int(r['requests']) for r in rows); pt=sum(int(r['prompt_tokens']) for r in rows)
        pool_req=int(rows[0]['requests']); pool_pt=int(rows[0]['prompt_tokens'])
        r6.append(dict(load=w,conditions=len(rows),req=req,pt=pt,ct=req*R6_OUT,avg_in=pt/req,avg_out=float(R6_OUT),
            pool_req=pool_req,pool_pt=pool_pt,pool_ct=pool_req*R6_OUT))
    r7=[]
    for w in ['sat_text','sat_long','sat_image','sat_mixed']:
        rows=[r for r in d['r7'] if r['workload']==w]
        if len({(r['prompt_tokens'],r['requests']) for r in rows})!=1: fail('R7 pool not constant: '+w)
        req=sum(int(r['requests']) for r in rows); pt=sum(int(r['prompt_tokens']) for r in rows)
        # Each condition runs two waves of the same 128-sample pool (256 requests).
        pool_req=int(rows[0]['requests'])//2; pool_pt=int(rows[0]['prompt_tokens'])//2
        r7.append(dict(load=w,conditions=len(rows),req=req,pt=pt,ct=req*R7_OUT,avg_in=pt/req,avg_out=float(R7_OUT),
            pool_req=pool_req,pool_pt=pool_pt,pool_ct=pool_req*R7_OUT))
    old=[r for r in d['r7'] if not r['workload'].startswith('sat_')]
    r7old=dict(conditions=len(old),req=sum(int(r['requests']) for r in old),pt=sum(int(r['prompt_tokens']) for r in old))
    r7old['ct']=r7old['req']*R7_OUT
    return closed,closed_tot,r6,r7,r7old


def with_len(rows,in_key='prompt_tokens_total',out_key='output_tokens_total'):
    out=[]
    for r in rows:
        q=dict(r)
        q['avg_in_len']=f(int(r[in_key])/int(r['requests']))
        q['avg_out_len']=f(int(r[out_key])/int(r['requests']))
        out.append(q)
    return out


def with_proto_len(rows,out_len):
    out=[]
    for r in rows:
        q=dict(r)
        q['completion_tokens']=str(int(r['requests'])*out_len)
        q['avg_in_len']=f(int(r['prompt_tokens'])/int(r['requests']),2)
        out.append(q)
    return out


def wl_single_table(closed):
    return table(['Experiment','Workload','Arms','Formal requests','Prompt tokens','Completion tokens','Avg input (tok/req)','Avg output (tok/req)','Prompt min–max (tok)','Completion min–max (tok)'],
        ([x['exp'],x['load'],x['arms'],x['req'],x['pt'],x['ct'],f(x['avg_in']),f(x['avg_out']),f"{x['pmin']}–{x['pmax']}",f"{x['omin']}–{x['omax']}"] for x in closed))


def wl_multi_table(rows):
    return table(['Workload','Conditions','Formal requests','Prompt tokens (executed)','Completion tokens (executed)','Avg input (tok/req)','Avg output (tok/req)','Frozen pool entries (requests)','Frozen pool prompt tokens','Frozen pool completion tokens'],
        ([x['load'],x['conditions'],x['req'],x['pt'],x['ct'],f(x['avg_in']),f(x['avg_out']),x['pool_req'],x['pool_pt'],x['pool_ct']] for x in rows))


def r7_sat_configs(d):
    """Saturation rows mix G16 and G32 graph-capture configurations. graph_max is the
    CUDA Graph capture size, max_num_seqs_per_engine the per-engine scheduling cap and
    concurrency the global client concurrency."""
    sat=[r for r in d['r7'] if r['workload'].startswith('sat_')]
    out=[]
    for task in dict.fromkeys(r['task'] for r in sat):
        rs=[r for r in sat if r['task']==task]
        out.append(dict(task=task,
            graph=','.join(map(str,sorted({int(r['graph_max']) for r in rs}))),
            seqs=','.join(map(str,sorted({int(r['max_num_seqs_per_engine']) for r in rs}))),
            concs=','.join(map(str,sorted({int(r['concurrency']) for r in rs})))))
    return out


def r7_config_table(configs):
    return table(['Saturation task','graph_max (CUDA Graph capture)','max_num_seqs_per_engine (per-engine cap)','Global client concurrency'],
        ([c['task'],c['graph'],c['seqs'],c['concs']] for c in configs))


def matrix_footprint(d):
    """Cumulative public aggregate matrix size for 09C2, 09C3, R6 and R7 only.
    Executed-workload counts, not a cross-pool Sample-ID de-duplicated measure."""
    rows=len(d['closed'])+len(d['r6'])+len(d['r7'])
    req=sum(int(r['requests']) for k in ('closed','r6','r7') for r in d[k])
    pt=sum(int(r['prompt_tokens_total']) for r in d['closed'])+sum(int(r['prompt_tokens']) for k in ('r6','r7') for r in d[k])
    ct=sum(int(r['output_tokens_total']) for r in d['closed'])+sum(int(r['requests']) for k in ('r6','r7') for r in d[k])*R6_OUT
    if (rows,req,pt,ct)!=(452,28304,17773725,915712): fail('Matrix footprint identity check failed')
    return dict(rows=rows,requests=req,prompt=pt,completion=ct,total=pt+ct)


def wl_home_table(closed_wl,r6_wl,r7_wl):
    """Homepage workload summary; all lengths are derived from the frozen CSVs."""
    rows=[]
    for w in ['TEXT','IMAGE']:
        cr=[x for x in closed_wl if x['load']==w]
        req=sum(x['req'] for x in cr); pt=sum(x['pt'] for x in cr); ct=sum(x['ct'] for x in cr)
        rows.append(['09C2 / 09C3',w,f(pt/req),f(ct/req,0),f'{req:,}'])
    for x in r6_wl:
        rows.append(['R6',x['load'],f(x['avg_in']),f(x['avg_out'],0),f"{x['req']:,}"])
    for x in r7_wl:
        rows.append(['R7 saturation',x['load'],f(x['avg_in']),f(x['avg_out'],0),f"{x['req']:,}"])
    return table(['Protocol','Workload','Avg input tokens','Fixed output tokens','Formal requests (executed)'],rows)


def admission_bins(root):
    """Read the R7 admission-bin definitions from the frozen supervisor reference."""
    rel=M+'/benchmarks/reference/mg04_supervisor.py.txt'
    p=root/rel
    if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root): fail('Missing/unsafe admission-bin source: '+rel)
    if p.read_bytes()!=git(root,'show','HEAD:'+rel): fail('Admission-bin source differs from HEAD: '+rel)
    txt=p.read_text(encoding='utf-8')
    sat=re.search(r'^SAT_BINS\s*=.*$',txt,re.M); ctx=re.search(r'^CTX_BINS\s*=.*$',txt,re.M)
    if not sat or not ctx: fail('Admission bin definitions missing: '+rel)
    return sat.group(0).strip(),ctx.group(0).strip()


# JOINT-02 class SLO recovered from the local historical archive
# (sched07f23_weighted_admission.py; not bundled in this repository).
JOINT02_WINDOW_S=40
JOINT02_KINDS=(('image',32,1000,2500),('short_text',24,1000,3000),('long_text',12,4000,6500),('long_output',12,1500,10000))
JOINT02_ARCHIVE_SHA='dcc12f56500660ce0ce07c38588fb744cc0d4afa26e53869eefa826597285d29'
JOINT02_ARCHIVE_REL='03-作品集/单卡推理优化/raw_archive/source_tree/vlm_teaching_lab/perf_lab/sched07f23_weighted_admission.py'


def slo_source(root):
    """Load the real Final Auto SLO constant and decision/aggregation lines."""
    rel=S+'/scripts/kernel01_final_auto.py'
    p=root/rel
    if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root): fail('Missing/unsafe SLO source: '+rel)
    raw=p.read_bytes()
    if raw!=git(root,'show','HEAD:'+rel): fail('SLO source differs from HEAD: '+rel)
    txt=raw.decode('utf-8')
    sat=re.search(r'^SLO = dict\([^\n]*\)$',txt,re.M)
    if not sat: fail('SLO constant missing: '+rel)
    lines=txt.splitlines()
    def one(needle):
        hits=[(i+1,l.strip()) for i,l in enumerate(lines) if needle in l]
        if len(hits)!=1: fail('SLO code line missing/ambiguous: '+needle)
        return hits[0]
    dec=one("r['slo']=r['offered_ttft_ms']")
    agg=one('result=dict(rate=rate')
    vals=dict(re.findall(r'(\w+)=(\d+)',sat.group(0)))
    return dict(path=rel,slo_line=sat.group(0).strip(),slo=vals,dec_line=dec[0],dec_text=dec[1],agg_line=agg[0],agg_text=agg[1],blob=blob(raw),sha=sha256(raw))


def joint02_archive_status():
    """Verify the local archived JOINT-02 thresholds when the archive is present.
    The public repository does not bundle this archive; absence is not an error."""
    p=Path('/home/ab123456/find_work')/JOINT02_ARCHIVE_REL
    if not p.is_file(): return dict(available=False,sha=JOINT02_ARCHIVE_SHA,path=JOINT02_ARCHIVE_REL)
    raw=p.read_bytes()
    if sha256(raw)!=JOINT02_ARCHIVE_SHA: fail('JOINT-02 archive hash mismatch')
    txt=raw.decode('utf-8')
    for kind,n,ttft,e2e in JOINT02_KINDS:
        if f'"{kind}": ({ttft}, {e2e})' not in txt: fail('JOINT-02 threshold mismatch: '+kind)
        if f'assert trace.count("{kind}") == {n}' not in txt: fail('JOINT-02 trace count mismatch: '+kind)
    return dict(available=True,sha=JOINT02_ARCHIVE_SHA,path=JOINT02_ARCHIVE_REL)


def joint_stats(d):
    """J0/J4/J7 aggregates from the frozen JOINT-02 CSV; headline identity is asserted."""
    def stats(cfg):
        rows=[r for r in d['joint'] if r['config']==cfg]
        if len(rows)!=2: fail('JOINT window count mismatch: '+cfg)
        offered=sum(int(r['offered']) for r in rows); rejected=sum(int(r['rejected']) for r in rows)
        return dict(offered=offered,rejected=rejected,slo=sum(int(r['slo_passed']) for r in rows),
            window=sum(float(r['window_goodput']) for r in rows)/len(rows))
    j0,j4,j7=stats('J0'),stats('J4'),stats('J7')
    for x in (j0,j4,j7): x['slo_pct']=100*x['slo']/x['offered']
    j4['x']=j4['window']/j0['window']; j7['x']=j7['window']/j0['window']
    if (j7['rejected'],round(j7['slo_pct'],3),round(j7['x'],4),j4['rejected'],round(j4['slo_pct'],1),round(j4['x'],2))!=(27,83.125,8.0625,0,85.0,8.0): fail('JOINT headline identity check failed')
    return j0,j4,j7


def joint02_table():
    total=sum(k[1] for k in JOINT02_KINDS)
    return table(['Class','Traffic share','Requests / 40 s window','TTFT SLO (ms)','E2E SLO (ms)'],
        ([[k, f'{100*n/total:.0f}%', str(n), f'≤{t}', f'≤{e}'] for k,n,t,e in JOINT02_KINDS]))


def svg_workload_lengths(closed,r6,r7):
    # Average input tokens per request; grouped by experiment protocol, zero-based axis.
    W=1080; H=430; left=64; bottom=332; chart_h=222; top=104
    bars=[]
    for x in closed:
        if x['exp']=='09C2': bars.append(('09C2\n'+x['load'],x['avg_in'],'#52677f'))
    for x in r6: bars.append(('R6\n'+x['load'],x['avg_in'],'#087f8c'))
    for x in r7: bars.append(('R7\n'+x['load'].replace('sat_',''),x['avg_in'],'#a05a00'))
    ymax=math.ceil(max(v for _,v,_ in bars)/300)*300; s=[]
    def t(x,y,txt,size=13,weight='400',anchor='start',fill='#20354a'):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{html.escape(str(txt))}</text>')
    def rect(x,y,w,h,c,rx=0): s.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" fill="{c}"/>')
    s.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img"><title>Average input length by experiment workload</title><g font-family="Arial, sans-serif">')
    rect(0,0,W,H,'#ffffff',12)
    t(22,32,'Average input length by experiment workload',23,'700')
    t(22,56,'Tokens per formal request, derived from frozen aggregate CSVs. Protocols differ; this is not a speed or quality comparison.',13)
    for i,(c,l) in enumerate([('#52677f','09C2/09C3 (same input plan)'),('#087f8c','R6 fixed pool'),('#a05a00','R7 saturation pool')]):
        rect(22+300*i,69,15,12,c,2);t(43+300*i,80,l,12)
    width=W-2*left; gw=width/len(bars); bw=min(46,gw*.5)
    for j in range(6):
        y=bottom-chart_h*j/5
        s.append(f'<path d="M{left} {y:.2f} H{left+width}" stroke="#e1e7ec" stroke-width="1"/>')
        t(left-8,y+4,f'{ymax*j/5:.0f}',10,anchor='end')
    for j,(lab,v,c) in enumerate(bars):
        cx=left+(j+.5)*gw; bh=v/ymax*chart_h
        rect(cx-bw/2,bottom-bh,bw,bh,c,3)
        t(cx,bottom-bh-6,f(v,1),10,anchor='middle',fill='#20354a')
        parts=lab.split('\n')
        t(cx,bottom+16,parts[0],10,anchor='middle')
        t(cx,bottom+28,parts[1],10,anchor='middle')
    t(22,H-16,'09C3 reuses the 09C2 TEXT/IMAGE input plan. R6: 32-sample pools; R7 saturation: 128-sample pools; all output lengths are protocol-fixed.',11,fill='#536579')
    s.append('</g></svg>\n');return ''.join(s)


def build(d,meta,root):
    out={}; sp,tp,dp=getpairs(d); closed_wl,closed_tot,r6_wl,r7_wl,r7old=wl_tables(d); fp=matrix_footprint(d)
    slosrc=slo_source(root); j0,j4,j7=joint_stats(d); joint02_archive_status()
    single=S+'/docs/latency_benchmark.md'; single_round=S+'/docs/latency_rounds.md'; multi=M+'/docs/latency_benchmark.md'; r6all=M+'/docs/latency_r6_full.md'; r7all=M+'/docs/latency_r7_full.md'; overview=D+'/README.md'; legacy=D+'/historical_latency.md'; op=S+'/docs/latency_open_loop.md'
    pass_n=sum(r['pass_gate'].lower()=='true' for r in d['gate'])
    if pass_n!=18: fail('R6 gate count mismatch')
    dp_pass=[r for r in d['r7cmp'] if r['base']=='DP2_W8_RR_SAT_G32' and r['test']=='DP2_W8_COST_SAT_G32']
    if len(dp_pass)!=16: fail('R7 routing comparison count mismatch')
    dp_n=sum(r['pass_gate'].lower()=='true' for r in dp_pass)
    ss=sp[0]; sc8=sp[2]; tc8=tp[3]; dm=next(x for x in dp if x[0]=='sat_mixed C32')
    # Hard sanity checks to protect headline identity in addition to pinned blobs.
    for value,target in [(ss[1]['output_tok_s'],37.074),(ss[2]['output_tok_s'],58.682),(sc8[2]['output_tok_s'],411.075),(tc8[2]['output_tps'],302.617),(dm[2]['output_tps'],266.25)]:
        if abs(float(value)-target)>.02: fail('Headline identity check failed')
    out[single]='# Single-GPU serving latency / 单卡推理延迟\n\nRTX 3090, WSL2, vLLM V1. Historical aggregates, not a new GPU benchmark.\n\n## 09C2: B1 BF16 vs B2 Dynamic Triton W8\n\nBoth use Compile + CUDA Graph, max model length 4096, token budget 2048, max seqs 8, memory budget 0.85, prefix caching off. TEXT: 33–34 input / 48 output tokens; IMAGE: 95 input / 32 output tokens. Two reversed service rounds; 490 formal requests across five arms. C1 TEXT has 6 requests per arm, C1 IMAGE 4; P95 is descriptive.\n\n'+pairtable(sp,S_MET)+'Source: '+source(single,'closed')+' · '+pathlink(single,S+'/docs/benchmark_protocol.md','protocol')+'.\n\n## 09C2 and 09C3: all arms, aggregate metrics\n\nB0 BF16 Eager; B1 BF16 Graph; B2 Dynamic Triton W8 Graph; B3 Hybrid Eager; B4 Hybrid Graph; B5 hybrid ablation (09C3 only). Do not pool experiments. B4 improves C1 TPOT but has higher TTFT and weaker high-concurrency throughput than B2.\n\n'
    for e in ['09C2','09C3']:
        out[single]+=f'### {e}\n\n'+rawtable(with_len([r for r in d['closed'] if r['experiment']==e]),['arm','workload','concurrency','requests','prompt_tokens_total','output_tokens_total','avg_in_len','avg_out_len'],S_MET,MET_LABEL)
    wl_single='## Workload characterization\n\nDerived from `closed_loop.csv` only. Execution totals sum every formal request in the aggregate table; the per-round (`closed_loop_phases.csv`) and Final Auto tables are separate job plans and are not added to these totals. 09C2 and 09C3 share the same TEXT/IMAGE input plan but run different arm sets; their throughputs must not be pooled.\n\n'+wl_single_table(closed_wl)+'Experiment totals: 09C2 '+str(closed_tot['09C2']['req'])+' requests / '+str(closed_tot['09C2']['pt'])+' prompt / '+str(closed_tot['09C2']['ct'])+' completion tokens; 09C3 '+str(closed_tot['09C3']['req'])+' / '+str(closed_tot['09C3']['pt'])+' / '+str(closed_tot['09C3']['ct'])+'; combined '+str(closed_tot['ALL']['req'])+' requests / '+str(closed_tot['ALL']['pt'])+' prompt / '+str(closed_tot['ALL']['ct'])+' completion tokens.\n\n09C2 uses five arms × 98 formal requests (49 per reversed block) = 490; 09C3 uses three arms × 98 = 294. TEXT carries 48 completion tokens per request, IMAGE 32. The aggregate CSV preserves request counts and length ranges but not distinct sample IDs, so a frozen-workload-pool entry count for 09C2/09C3 cannot be reconstructed from it; only the per-block plan (49 requests) and the per-request ranges above are asserted.\n\n'
    out[single]+=wl_single+'## Further evidence\n\n- '+pathlink(single,single_round,'All individual rounds and Final Auto fixed-concurrency jobs')+'\n- '+pathlink(single,op,'Open-loop SLO and goodput')+'\n\nTTFT: first SSE content minus request start. TPOT: first-to-last SSE content duration / max(output tokens − 1, 1). E2E: request start to completion. Percentiles use pooled request samples with linear interpolation. TPOT is a client approximation, not a percentile of individual inter-token gaps. Throughput sums completed output tokens over summed wave duration. Never derive TPOT from inverse aggregate throughput.\n'
    out[single_round]='# Single-GPU per-round and Final Auto latency\n\nSeparate experiments and jobs; no averaging of percentiles. '+source(single_round,'phases')+' · '+source(single_round,'final')+'\n\n'
    for e in ['09C2','09C3']:
        out[single_round]+=f'## {e} phases\n\n'+rawtable(with_len([r for r in d['phases'] if r['experiment']==e]),['round','arm','workload','concurrency','requests','prompt_tokens_total','output_tokens_total','avg_in_len','avg_out_len'],S_MET,MET_LABEL)
    out[single_round]+='## Final Auto fixed-concurrency (current)\n\n'+rawtable(with_len(d['final']),['job','workload','concurrency','requests','prompt_tokens_total','output_tokens_total','avg_in_len','avg_out_len'],S_MET,MET_LABEL)+'The incomplete unlocked run is excluded.\n'
    op_slo=('## Final Auto SLO (20 s windows)\n\n'
      'Each offered rate runs for 20 s, 20% image, max 32 outstanding; client waiting is included. Source: '+pathlink(op,slosrc['path'],'scripts/kernel01_final_auto.py')+' (blob `'+slosrc['blob'][:12]+'…`, sha256 `'+slosrc['sha'][:16]+'…`; decision line '+str(slosrc['dec_line'])+', aggregation line '+str(slosrc['agg_line'])+').\n\n'
      'SLO constant (verbatim):\n\n```python\n'+slosrc['slo_line']+'\n```\n\n'
      +table(['SLI','Threshold','Decision input'],[
        ['TTFT','≤'+slosrc['slo']['ttft_ms']+' ms','offered TTFT includes client queue'],
        ['TPOT','≤'+slosrc['slo']['tpot_ms']+' ms/token','client SSE estimate'],
        ['E2E','≤'+slosrc['slo']['e2e_ms']+' ms','offered E2E includes queue'],
        ['Max SSE content gap','≤'+slosrc['slo']['max_content_gap_ms']+' ms','max inter-content gap']])
      +'Per-request decision (verbatim):\n\n```python\n'+slosrc['dec_text']+'\n```\n\n'
      'Goodput aggregation (verbatim):\n\n```python\n'+slosrc['agg_text']+'\n```\n\n'
      '**Metric distinctions.** SLI: measured latency/throughput quantity (TTFT, TPOT, E2E, content gap). Per-request SLO decision: threshold check on one request. Offered SLO Attainment: SLO-good / all offered requests, including rejections, timeouts and errors. Window Goodput: SLO-good requests completed inside the window / window seconds (20 s here). Cohort Goodput: SLO-good / (window + drain). Relative performance gate: paired throughput/latency-ratio test across matched runs (R6/R7), not an absolute SLO. 20 s windows only; no production 99%/99.9% long-run guarantee is validated.\n\n')
    op_joint=('## JOINT-02 (separate protocol)\n\n2 req/s × 40 s per window, 80 requests per window, two windows per configuration; mixed trace and class-specific SLO. Window goodput counts completed-in-window SLO requests; offered SLO includes drain; rejections/timeouts remain in denominator.\n\n'
      '### Class SLO thresholds\n\n'+joint02_table()+
      'Thresholds and decision/aggregation code were recovered from the local historical archive `'+JOINT02_ARCHIVE_REL+'` (SHA256 `'+JOINT02_ARCHIVE_SHA+'`; not bundled in this repository). Decision and aggregation logic (reformatted from the archived source):\n\n```python\nttft_slo, e2e_slo = SLO[item["kind"]]\n\nslo_pass = (\n    valid\n    and ttft <= ttft_slo\n    and e2e <= e2e_slo\n)\n```\n\n```python\n"window_goodput": round(\n    sum(r["within_window"] for r in good)\n    / window_s, 5\n),\n"cohort_goodput": round(\n    len(good) / duration, 5\n),\n```\n\nRecovery status: threshold values (1000/2500, 1000/3000, 4000/6500, 1500/10000 ms) and the decision/aggregation functions were recovered and hash-checked. **The original rationale for choosing these threshold values was not found in the local archive; it is not reconstructed, and no post-hoc justification is presented as historical evidence.**\n\n'
      'J7 vs J0: '+f(j7['x'])+'× Window Goodput ('+f(j7['window'],4)+' vs '+f(j0['window'],4)+' req/s), '+str(j7['rejected'])+'/'+str(j7['offered'])+' actively rejected, '+f(j7['slo_pct'],3)+'% offered SLO. J4: '+str(j4['rejected'])+' rejected, '+f(j4['slo_pct'],2)+'% offered SLO, '+f(j4['x'])+'× Window Goodput. 40 s windows only; not long-term capacity.\n\n')
    out[op]='# Open-loop SLO and goodput / 开环负载\n\n'+op_slo+'## Final Auto open-loop table\n\n'+table(['job','offered req/s','offered','success','rejected','SLO good','within window','SLO %','window req/s','cohort req/s'],([r[k] for k in ['job','rate','offered','success','rejected','good','within']]+[f(float(r['slo_fraction'])*100),f(r['window_goodput']),f(r['cohort_goodput'])] for r in d['open']))+'Source: '+source(op,'open')+'.\n\n'+op_joint+'### All JOINT-02 windows\n\n'+table(['Config','Phase','Variant','Budget','Policy','Offered','Rejected','Timeouts','SLO passed','Window goodput','Cohort goodput'],([r[k] for k in ['config','phase','variant','budget','policy','offered','rejected','timeouts','slo_passed']]+[f(r['window_goodput'],4),f(r['cohort_goodput'],4)] for r in d['joint']))+'Source: '+source(op,'joint')+' · '+pathlink(op,S+'/docs/benchmark_protocol.md','protocol')+'. No reconstructed latency percentiles.\n'
    wl_multi=('## Workload characterization\n\n'
      'Execution totals are summed from the aggregate matrices `r6_matrix.csv` and `r7_saturation_matrix.csv` only. The R6 gate table, the R7 comparison table and per-round tables are derived subsets and are not added again. Completion tokens use the frozen protocol length (32 output tokens per request, '+pathlink(multi,M+'/docs/benchmark_methodology.md','methodology')+'); the aggregate CSVs store prompt totals but no completion column.\n\n'
      '### R6 fixed-concurrency pool\n\n'+wl_multi_table(r6_wl)+
      'R6 uses four 32-entry frozen workload pools (text, long, image, mixed). Each workload is replayed by 11 tasks × 5 concurrencies = 55 conditions × 32 requests = 1,760 formal requests. The frozen-pool columns count each pool once; no cross-pool Sample-ID de-duplication is performed, because mixed pools reuse text/long/image samples.\n\n'
      '### R7 saturation pool\n\n'+wl_multi_table(r7_wl)+
      'R7 saturation adds four 128-entry frozen workload pools; each condition runs two waves (256 requests) over the same pool. The saturation matrix mixes G16 and G32 graph-capture configurations and must not be labeled uniformly G32.\n\n'+r7_config_table(r7_sat_configs(d))+
      'Here `graph_max` is the CUDA Graph capture size, `max_num_seqs_per_engine` the per-engine scheduling cap, and global concurrency is the client-side concurrency. Admission ranges in '+pathlink(multi,M+'/benchmarks/reference/mg04_supervisor.py.txt','mg04_supervisor.py.txt')+": `SAT_BINS = {'sat_text': (16, 512), 'sat_long': (768, 3500)}`; `CTX_BINS = {'ctx4k': (3072, 4000), 'ctx8k': (6144, 8100), 'ctx16k': (12288, 16200), 'ctx32k': (24576, 32600)}`. These are selection (admission) bins, not measured sample minimum/maximum lengths; the averages above are derived from CSV prompt totals.\n\n"
      'R7 old/protocol rows (PP2 partitions, NCCL ablations) replay the R6 32-entry pools: '+str(r7old['conditions'])+' conditions, '+str(r7old['req'])+' formal requests, '+str(r7old['pt'])+' prompt and '+str(r7old['ct'])+' completion tokens. They add no new frozen-pool entries and are excluded from the R7 saturation pool count. Frozen-pool sums are per workload pool; no cross-pool Sample-ID de-duplication is performed, and mixed pools intentionally reuse text/long/image samples.\n\n')
    out[multi]='# Multi-GPU latency / 多卡推理延迟\n\nDual RTX 3090 in WSL2, no usable P2P; NCCL SHM. Qwen3-VL-8B-Instruct, fixed 32 output tokens; temperature 0, ignore_eos. R6 uses 32 requests per condition; R7 saturation uses two waves of 128 requests (reused pool). Nearest-rank per protocol; P95 is descriptive. TTFT/TPOT are SSE-client metrics, not direct GPU kernel time.\n\n## R6 same-G16 TP2 BF16 → rank-local W8 (20 conditions)\n\n'+pairtable(tp,M_MET)+'Source: '+source(multi,'r6')+'. BF16 row `TP2_G16`, W8 row `TP2_W8_LOCAL_G16`. Same capture range. R6 evidence was verified against the historical archive in the existing project; this update reads public aggregates only.\n\n## R6 paired gate\n\n18/20 pass. Both waves require ≥1.05× throughput and TTFT/TPOT P95 ratios ≤1.10 with matched inputs. text C2 fails one wave TTFT; image C16 regresses in throughput and TTFT. Do not substitute aggregate ratios for wave gates.\n\n'+table(['Workload','C','Throughput ratio','TTFT P95 ratio','TPOT P95 ratio','Min wave speedup','Max wave TTFT ratio','Max wave TPOT ratio','Gate'],([r['workload'],r['concurrency']]+[f(r[k],4) for k in ['speedup','ttft_ratio','tpot_ratio','min_wave_speedup','max_wave_ttft_ratio','max_wave_tpot_ratio']]+[r['pass_gate']] for r in d['gate']))+'Source: '+source(multi,'gate')+'.\n\n## R7 DP2 RR → COST, same G32\n\n'+pairtable(dp,M_MET)+f'Paired gate: {dp_n}/16 pass (not universally beneficial). In mixed C32, median TTFT and TPOT increase while tails improve. Cost = in-flight request estimate, not KV-aware scheduling.\n\nSource: '+source(multi,'r7')+' · '+source(multi,'r7cmp')+'.\n\n## R7 short-text saturation (single replica vs DP2)\n\n'+rawtable([r for r in d['r7'] if r['workload']=='sat_text' and r['task'] in ['TP1_W8_SAT_G32','DP2_W8_RR_SAT_G32','DP2_W8_COST_SAT_G32']],['task','concurrency','requests'],M_MET,MET_LABEL)+'At C64, DP2 RR has higher throughput and lower TTFT P95 than TP1, but higher TPOT P95. Different topology and replica count, not universal scaling.\n\n## PP2 layer partition\n\n'+rawtable([r for r in d['r6'] if r['task']=='PP2_G16' and r['workload']=='text'],['task','concurrency','requests'],M_MET,MET_LABEL)+rawtable([r for r in d['r7'] if r['task'] in ['PP2_L16_20_G16','PP2_L20_16_G16'] and r['workload']=='text'],['task','concurrency','requests'],M_MET,MET_LABEL)+'18/18 is R6, 16/20 and 20/16 R7 old protocol; not a same-batch causal ablation. Both alternative partitions 0/20 gate. TP2 G32 and three real-context tasks skipped; no fabricated results.\n\n'+wl_multi+'## Full matrices\n\n- '+pathlink(multi,r6all,'R6: all 220 aggregate rows')+'\n- '+pathlink(multi,r7all,'R7: all 192 aggregate rows')+'\n- '+pathlink(multi,M+'/docs/benchmark_methodology.md','Protocol and evidence grading')+'\n'
    out[r6all]='# R6 complete latency matrix\n\nHistorical aggregate rows; source: '+source(r6all,'r6')+'. See '+pathlink(r6all,multi,'scope and protocol')+'.\n\n'
    out[r7all]='# R7 complete latency matrix\n\nHistorical aggregate rows; source: '+source(r7all,'r7')+'. `sat` and `old` are different protocols. See '+pathlink(r7all,multi,'scope and protocol')+'.\n\n'
    for key,path in [('r6',r6all),('r7',r7all)]:
        for task in dict.fromkeys(r['task'] for r in d[key]):
            ids=['runner','weight_mode','workload','concurrency','requests','prompt_tokens','completion_tokens','avg_in_len']+(['protocol','graph_max','max_num_seqs_per_engine'] if key=='r7' else [])
            out[path]+=f'## {task}\n\n'+rawtable(with_proto_len([r for r in d[key] if r['task']==task],R6_OUT if key=='r6' else R7_OUT),ids,M_MET,MET_LABEL)
    # Legacy experiments keep their original aggregate semantics; LM-head derived quantiles explicitly new.
    out[legacy]='# Independent historical serving experiments / 早期独立实验\n\nDo not combine these with 09C2 MLP or R6/R7 results.\n\n## Exp08 scheduler token-budget sweep\n\nReported means of measured runs; not request P50/P95.\n\n'+rawtable(d['exp08'],['mbt','workload','target_concurrency','prompt_tokens','completion_tokens','n_measured'],['mean_ttft_ms_mean','mean_ttft_ms_sd','mean_tpot_ms_mean','mean_tpot_ms_sd','output_throughput_mean'],['TTFT mean (ms)','TTFT SD','TPOT mean (ms/tok)','TPOT SD','Output tok/s mean'])+'Source: '+source(legacy,'exp08')+'.\n\n## Exp11 prefix-reuse interaction\n\nOriginal aggregate values and block minima/maxima, not request percentiles.\n\n'+rawtable(d['exp11'],['reuse','mbt','n_bursts','n_blocks'],['compute_per_request','ttft_ms','ttft_ms_block_min','ttft_ms_block_max','tpot_ms','tpot_ms_block_min','tpot_ms_block_max','out_tok_s'])+'Source: '+source(legacy,'exp11')+'.\n\n## LM Head independent ABBA/BAAB\n\nDerived request-level descriptive P50/P95 using linear interpolation within each original stage, plus pooled mode. BF16 weights remained resident; not a memory-saving claim. No significance or full-model MLP attribution. E2E only where source contains it. No throughput inferred from reciprocal TPOT.\n\n'
    def quant(vals,p):
        vals=sorted(vals); z=(len(vals)-1)*p; lo=int(z); return vals[lo]+(vals[min(lo+1,len(vals)-1)]-vals[lo])*(z-lo)
    for key in ['vec4','abba','baab']:
        rows=d[key]; rr=[]
        for group in ['stage','mode']:
            for v in dict.fromkeys(r[group] for r in rows):
                a=[r for r in rows if r[group]==v]; line=[group,v,len(a)]
                for k in ['ttft_ms','tpot_ms','e2e_ms']:
                    vals=[float(r[k]) for r in a] if k in a[0] else []
                    line.extend([f(statistics.mean(vals)),f(quant(vals,.5)),f(quant(vals,.95))] if vals else ['—']*3)
                rr.append(line)
        out[legacy]+=f'### {key}\n\n'+table(['Group','Value','n','TTFT mean','TTFT P50','TTFT P95','TPOT mean','TPOT P50','TPOT P95','E2E mean','E2E P50','E2E P95'],rr)+'Source: '+source(legacy,key)+'.\n\n'
    tl8=next(x for x in tp if x[0]=='long C8')
    ti8=next(x for x in tp if x[0]=='image C8')
    heads=[('Single GPU B1→B2 TEXT C1',ss,S_MET,'s'),('Single GPU B1→B2 TEXT C8',sc8,S_MET,'s'),
           ('TP2 BF16→W8 G16 TEXT C8',tc8,M_MET,'m'),('TP2 BF16→W8 long C8',tl8,M_MET,'m'),
           ('TP2 BF16→W8 image C8',ti8,M_MET,'m'),('DP2 RR→COST G32 mixed C32',dm,M_MET,'m')]
    def head_meta(a,kind):
        req=int(a['requests'])
        pin=int(a['prompt_tokens_total']) if kind=='s' else int(a['prompt_tokens'])
        pout=int(a['output_tokens_total']) if kind=='s' else req*R6_OUT
        return f(pin/req), f(pout/req,0), a['concurrency']
    def highlights():
        rows=[]
        for name,(_,a,b),keys,kind in heads:
            ai,ot,cc=head_meta(a,kind)
            rows.append([name,cc,ai,ot]+[f(a[k])+' → '+f(b[k])+' ('+delta(a[k],b[k])+')' for k in [keys[6],keys[1],keys[3],keys[5]]])
        return table(['Comparison','Concurrency','Avg Input Tokens','Output Tokens','Output tok/s','TTFT P95 (ms)','TPOT P95 (ms/tok)','E2E P95 (ms)'],rows)
    wl_rows=([x['exp']+' '+x['load'],f(x['avg_in']),f(x['avg_out']),x['req'],x['pt'],x['ct']] for x in closed_wl)
    wl_rows=list(wl_rows)+[[('R6 '+x['load']),f(x['avg_in']),f(x['avg_out']),x['req'],x['pt'],x['ct']] for x in r6_wl]+[[('R7 sat '+x['load'].replace('sat_','')),f(x['avg_in']),f(x['avg_out']),x['req'],x['pt'],x['ct']] for x in r7_wl]
    wl_overview='## Workload characterization\n\n![Average input length by experiment workload](workload_lengths.svg)\n\n'+table(['Experiment workload','Avg input (tok/req)','Avg output (tok/req)','Formal requests (executed)','Prompt tokens (executed)','Completion tokens (executed)'],wl_rows)+'Execution requests repeat fixed pools: R6 replays four 32-entry pools; R7 saturation replays four 128-entry pools. Frozen-pool entries, G16/G32 configurations and admission bins are in '+pathlink(overview,multi,'the multi-GPU report')+'. Totals are not re-added from per-round, gate or comparison tables; 09C2/09C3 cannot be reconstructed as frozen-pool entries from the aggregate CSV.\n\n'
    fp_overview='## Public aggregate matrix footprint\n\nScope: the 09C2, 09C3, R6 and R7 public aggregate matrices only (`closed_loop.csv`, `r6_matrix.csv`, `r7_saturation_matrix.csv`). Open-loop, JOINT-02, per-round, Final Auto, gate/comparison and historical Scheduler/LM-Head tables are excluded. These are executed-workload counts, not a cross-pool Sample-ID de-duplicated measure.\n\n'+table(['Metric','Count'],[['Aggregate performance rows',f"{fp['rows']:,}"],['Formal requests',f"{fp['requests']:,}"],['Prompt tokens',f"{fp['prompt']:,}"],['Completion tokens',f"{fp['completion']:,}"],['Cumulative input+output tokens',f"{fp['total']:,}"]])+'Completion tokens use the frozen 32-output protocol length for R6/R7.\n\n'
    out[overview]='# Latency benchmark evidence / 延迟性能证据\n\nHistorical data views generated from pinned public Git blobs; no new GPU run. All quantities below preserve experiment-specific semantics.\n\n'+highlights()+wl_overview+fp_overview+'## Charts\n\n![Single GPU P95](single_gpu.svg)\n\n![Single GPU P50](single_gpu_p50.svg)\n\n![TP2 P95](tp2.svg)\n\n![TP2 P50](tp2_p50.svg)\n\n![DP routing](dp_routing.svg)\n\n![DP saturation](dp_saturation.svg)\n\n![Average input length](workload_lengths.svg)\n\n## Detailed tables\n\n- '+pathlink(overview,single,'Single GPU: 09C2/09C3 all conditions')+'\n- '+pathlink(overview,single_round,'Single GPU: all per-round / Final Auto jobs')+'\n- '+pathlink(overview,op,'Open-loop SLO and goodput')+'\n- '+pathlink(overview,multi,'Multi-GPU: TP2, DP2 and PP2 comparisons')+'\n- '+pathlink(overview,r6all,'R6 full matrix')+'\n- '+pathlink(overview,r7all,'R7 full matrix')+'\n- '+pathlink(overview,legacy,'Independent Scheduler and LM Head results')+'\n- [Source manifest](source_manifest.json)\n\n## Interpretation\n\nTTFT is first SSE content latency; TPOT is per-request first-to-last SSE content duration divided by output-token count minus one (with the protocol-specific guard). E2E includes completion. P50/P95 are request-level descriptions, not production latency guarantees. Single-GPU 09C2 and R6/R7 use different input/output lengths, percentile conventions and workloads; do not compare across protocols to claim acceleration. DP mixed C32 improves tail latency but increases median latency. Open-loop files do not preserve exact per-request TTFT/TPOT; missing percentiles remain missing.\n\nValidate the published views with `python3 docs/latency_benchmark/generate.py --repo . --check` from the repository root.\n'
    out[D+'/single_gpu.svg']=svg_panels('Single GPU | 09C2 B1 to B2','RTX 3090; same Compile + CUDA Graph; TEXT 48 output, IMAGE 32 output',sp,[S_MET[i] for i in [1,3,6]],[MET_LABEL[i] for i in [1,3,6]],['BF16 B1','Dynamic W8 B2'])
    out[D+'/tp2.svg']=svg_panels('TP2 | R6 same-G16 short text','Dual RTX 3090; rank-local W8; 32 output tokens',tp[:5],[M_MET[i] for i in [1,3,6]],[MET_LABEL[i] for i in [1,3,6]],['BF16 G16','W8 G16'])
    out[D+'/dp_routing.svg']=svg_panels('DP2 | R7 mixed workload routing','G32; two replicas; RR vs in-flight cost; 256 requests per condition', [p for p in dp if p[0].startswith('sat_mixed')],[M_MET[i] for i in [1,3,6]],[MET_LABEL[i] for i in [1,3,6]],['Round Robin','Cost routing'])
    out[D+'/single_gpu_p50.svg']=svg_panels('Single GPU | 09C2 B1 to B2 (median)','Same protocol; per-request P50 latency and aggregate throughput',sp,[S_MET[i] for i in [0,2,6]],[MET_LABEL[i] for i in [0,2,6]],['BF16 B1','Dynamic W8 B2'])
    out[D+'/tp2_p50.svg']=svg_panels('TP2 | R6 same-G16 short text (median)','Dual RTX 3090; 32 output tokens',tp[:5],[M_MET[i] for i in [0,2,6]],[MET_LABEL[i] for i in [0,2,6]],['BF16 G16','W8 G16'])
    sat=[('C'+str(c),select(d['r7'],task='TP1_W8_SAT_G32',workload='sat_text',concurrency=c),select(d['r7'],task='DP2_W8_RR_SAT_G32',workload='sat_text',concurrency=c)) for c in [16,32,64,128]]
    out[D+'/dp_saturation.svg']=svg_panels('R7 | Saturation: TP1 vs DP2 RR','Same R7 short-text pool; different topology and replica count',sat,[M_MET[i] for i in [1,3,6]],[MET_LABEL[i] for i in [1,3,6]],['TP1 W8 G32','DP2 W8 RR G32'])
    out[D+'/workload_lengths.svg']=svg_workload_lengths(closed_wl,r6_wl,r7_wl)
    out[D+'/source_manifest.json']=json.dumps({'scope':'Public aggregate blobs checked; no GPU rerun; derived views only','sources':meta},indent=2,ensure_ascii=False,sort_keys=True)+'\n'
    return out,highlights(),pairtable(sp,S_MET),pairtable([tc8,dm],M_MET)


def replace_block(old,block,anchor):
    if old.count(BEGIN)!=old.count(END) or old.count(BEGIN)>1: fail('Malformed README marker')
    payload=BEGIN+'\n\n'+block.strip()+'\n\n'+END+'\n\n'
    if BEGIN in old:
        a=old.index(BEGIN); b=old.index(END)+len(END)
        if old.index(END)<a: fail('Invalid marker order')
        return old[:a]+payload+old[b:].lstrip('\n')
    if old.count(anchor)!=1: fail('README anchor missing/ambiguous: '+anchor)
    return old.replace(anchor,payload+anchor,1)


def plan(root,d,meta):
    out,highlights,single_table,multi_table=build(d,meta,root)
    out[D+'/generate.py']=Path(__file__).read_text(encoding='utf-8')
    closed_wl,closed_tot,r6_wl,r7_wl,r7old=wl_tables(d)
    r6d={x['load']:x for x in r6_wl}; r7d={x['load']:x for x in r7_wl}
    fp=matrix_footprint(d)
    wl_home=wl_home_table(closed_wl,r6_wl,r7_wl)
    satb,ctxb=admission_bins(root)
    scale=('Scale: '+f"{fp['rows']:,}"+' aggregate performance rows, '+f"{fp['requests']:,}"+' formal request executions, and '+f"{fp['total']/1e6:.2f}"+'M cumulative input+output tokens across the 09C2, 09C3, R6 and R7 public aggregate matrices (executed workload; not a cross-pool Sample-ID de-duplicated measure).',
      '规模：'+f"{fp['rows']:,}"+' 行聚合性能记录、'+f"{fp['requests']:,}"+' 条请求执行记录、'+f"{fp['total']/1e6:.2f}"+'M 累计输入输出 Token；范围仅 09C2、09C3、R6、R7 公开聚合矩阵（执行工作量，非跨池 Sample-ID 去重口径）。')
    bins_note=('R7 saturation admission ranges in '+pathlink('README.md',M+'/benchmarks/reference/mg04_supervisor.py.txt','mg04_supervisor.py.txt')+': `'+satb+'`; `'+ctxb+'` (context family). These are selection (admission) bins, not measured sample minimum/maximum lengths; averages above are computed from CSV prompt totals. No cross-pool Sample-ID de-duplication is performed.',
      'R7 饱和的筛选区间（'+pathlink('README.md',M+'/benchmarks/reference/mg04_supervisor.py.txt','mg04_supervisor.py.txt')+'）：`'+satb+'`；`'+ctxb+'`（context 家族）。这些是筛选（准入）区间，不是实测样本最小/最大长度；上表平均长度由 CSV prompt 总量计算。未做跨池 Sample-ID 去重。')
    slosrc=slo_source(root); j0,j4,j7=joint_stats(d)
    pass_n=sum(r['pass_gate'].lower()=='true' for r in d['gate'])
    dp_pass=[r for r in d['r7cmp'] if r['base']=='DP2_W8_RR_SAT_G32' and r['test']=='DP2_W8_COST_SAT_G32']
    dp_n=sum(r['pass_gate'].lower()=='true' for r in dp_pass)
    if (pass_n,len(dp_pass),dp_n)!=(18,16,5): fail('Gate summary mismatch')
    fa_table=table(['Final Auto SLO','Threshold','Window'],[
      ['TTFT','≤'+slosrc['slo']['ttft_ms']+' ms','20 s'],
      ['TPOT','≤'+slosrc['slo']['tpot_ms']+' ms/token','20 s'],
      ['E2E','≤'+slosrc['slo']['e2e_ms']+' ms','20 s'],
      ['Max SSE content gap','≤'+slosrc['slo']['max_content_gap_ms']+' ms','20 s']])
    gate_table=table(['R6/R7 gate','Threshold','Scope'],[
      ['Throughput speedup','≥1.05×','both waves'],
      ['TTFT P95 ratio','≤1.10','both waves'],
      ['TPOT P95 ratio','≤1.10','both waves'],
      ['Observed pass','R6 '+str(pass_n)+'/20; R7 DP2 RR→COST '+str(dp_n)+'/'+str(len(dp_pass)),'paired runs']])
    concept_table=table(['Concept','Definition'],[
      ['SLI','measured latency/throughput quantity (TTFT, TPOT, E2E, content gap)'],
      ['Per-request SLO decision','threshold check on one request'],
      ['Offered SLO Attainment','SLO-good / all offered requests, including rejections and timeouts'],
      ['Window Goodput','in-window SLO-good requests / window seconds'],
      ['Cohort Goodput','SLO-good requests / (window + drain)'],
      ['Relative performance gate','paired ratio test across matched runs (R6/R7), not an absolute SLO']])
    slo_home=('### Service-Level Objectives and Performance Gates\n\n'
      '**Final Auto absolute SLO** (20 s windows; `scripts/kernel01_final_auto.py`; all four must hold):\n\n'+fa_table+
      '**JOINT-02 class SLO** (40 s windows, 2 req/s, 80 requests/window):\n\n'+joint02_table()+
      '**R6/R7 relative regression gates**:\n\n'+gate_table+
      '**Metric distinctions**:\n\n'+concept_table+
      'J7 vs J0: '+f(j7['x'])+'× Window Goodput, '+str(j7['rejected'])+'/'+str(j7['offered'])+' actively rejected, '+f(j7['slo_pct'],3)+'% offered SLO; J4: '+str(j4['rejected'])+' rejected, '+f(j4['slo_pct'],2)+'% offered SLO, '+f(j4['x'])+'× Window Goodput. Only 20 s / 40 s test windows; no production 99%/99.9% long-run guarantee is validated. JOINT-02 threshold rationale is not recovered; see '+pathlink('README.md',S+'/docs/latency_open_loop.md','the open-loop report')+'.\n\n',
      '### 服务质量目标与性能门禁\n\n'
      '**Final Auto 绝对 SLO**（20 秒窗口；`scripts/kernel01_final_auto.py`；四项全部满足才算达标）：\n\n'+fa_table+
      '**JOINT-02 分类 SLO**（40 秒窗口，2 req/s，80 请求/窗口）：\n\n'+joint02_table()+
      '**R6/R7 相对回归门禁**：\n\n'+gate_table+
      '**指标区分**：\n\n'+concept_table+
      'J7 对 J0：'+f(j7['x'])+'× Window Goodput、'+str(j7['rejected'])+'/'+str(j7['offered'])+' 主动拒绝、'+f(j7['slo_pct'],3)+'% Offered SLO；J4：'+str(j4['rejected'])+' 拒绝、'+f(j4['slo_pct'],2)+'% Offered SLO、'+f(j4['x'])+'× Window Goodput。仅 20 秒 / 40 秒测试窗口，未验证生产级 99%/99.9% 长期承诺；JOINT-02 阈值制定依据未恢复，详见'+pathlink('README.md',S+'/docs/latency_open_loop.md','开环报告')+'。\n\n')
    wl_single=('Workload lengths (closed_loop.csv): TEXT '+f(closed_wl[0]['avg_in'])+' input / 48 output tokens per request; IMAGE '+f(closed_wl[1]['avg_in'])+' / 32. 09C2 = 490 formal requests (5 arms), 09C3 = 294 (3 arms); 49 requests per arm-block.',
      '工作负载长度（closed_loop.csv）：TEXT 每请求输入 '+f(closed_wl[0]['avg_in'])+'、输出 48 token；IMAGE '+f(closed_wl[1]['avg_in'])+' / 32。09C2 共 490 条正式请求（5 个 arm），09C3 294 条（3 个 arm）；每个 arm-block 49 条。')
    wl_multi=('Workload lengths: R6 text '+f(r6d['text']['avg_in'])+', long '+f(r6d['long']['avg_in'])+', image '+f(r6d['image']['avg_in'])+', mixed '+f(r6d['mixed']['avg_in'])+'; R7 saturation text '+f(r7d['sat_text']['avg_in'])+', long '+f(r7d['sat_long']['avg_in'])+', image '+f(r7d['sat_image']['avg_in'])+', mixed '+f(r7d['sat_mixed']['avg_in'])+'; all 32 output tokens per request. Execution totals repeat frozen workload pools; see the workload table. The saturation matrix mixes G16 and G32 graph-capture configurations; R7 admission bins are selection ranges, not sample min/max.',
      '工作负载长度：R6 text '+f(r6d['text']['avg_in'])+'、long '+f(r6d['long']['avg_in'])+'、image '+f(r6d['image']['avg_in'])+'、mixed '+f(r6d['mixed']['avg_in'])+'；R7 饱和 text '+f(r7d['sat_text']['avg_in'])+'、long '+f(r7d['sat_long']['avg_in'])+'、image '+f(r7d['sat_image']['avg_in'])+'、mixed '+f(r7d['sat_mixed']['avg_in'])+'；输出均为 32 token/请求。执行总量重复冻结工作负载池，详见工作负载表。饱和矩阵混合 G16 与 G32 图捕获配置；R7 准入区间为筛选范围，不是样本最小/最大长度。')
    readmes={}
    for path,anchor,kind,zh in [
      ('README.md','## Multi-GPU Inference & Communication (MG04 R7)','root',False),
      ('README.zh-CN.md','## 多卡推理与通信（MG04 R7）','root',True),
      (S+'/README.md','## Results at a glance','single',False),
      (S+'/README_CN.md','## 结果一览','single',True),
      (M+'/README.md','## Results at a glance','multi',False),
      (M+'/README.zh-CN.md','## 结果快照','multi',True)]:
        p=root/path
        if not p.is_file() or p.is_symlink(): fail('Missing README: '+path)
        old=p.read_text(encoding='utf-8')
        heading='## 延迟与吞吐对照' if zh else '## Latency and throughput'
        if kind=='root':
            wl_heading='\n\n### 实验工作负载\n\n' if zh else '\n\n### Benchmark Workloads\n\n'
            block=(heading+'\n\n'+highlights
              +('历史聚合指标：P95 为描述性结果。不同协议不可直接计算加速比；DP 混合负载 C32 的中位延迟有所上升。' if zh else 'Historical aggregate results; P95 is descriptive. No cross-protocol speedup claim. DP mixed C32 median latency increases.')
              +'\n\n'+scale[1 if zh else 0]
              +wl_heading+wl_home
              +bins_note[1 if zh else 0]
              +'\n\n'+slo_home[1 if zh else 0]
              +pathlink(path,D+'/README.md','完整延迟矩阵、图表、实验口径' if zh else 'Full latency matrices, charts and measurement protocols')
              +'\n\n![09C2 latency]('+D+'/single_gpu.svg)\n\n![R6 TP2 latency]('+D+'/tp2.svg)\n\n![Average input length]('+D+'/workload_lengths.svg)\n')
        elif kind=='single':
            block=heading+'\n\n'+single_table+('同 Compile + CUDA Graph，B1 → B2；短文本固定48输出 token、图文32。P95 为小样本描述性结果。' if zh else '09C2 B1 → B2, same Compile + CUDA Graph; TEXT 48 and IMAGE 32 output tokens. P95 is descriptive.')+' '+wl_single[1 if zh else 0]+'\n\n'+pathlink(path,S+'/docs/latency_benchmark.md','全部延迟结果' if zh else 'Full latency evidence')+' · '+pathlink(path,S+'/docs/latency_rounds.md','逐轮与复测' if zh else 'Per-round and Final Auto')+' · '+pathlink(path,S+'/docs/latency_open_loop.md','开环与 SLO' if zh else 'Open-loop and SLO')+'\n'
        else:
            block=heading+'\n\n'+multi_table+('第一行 R6 TP2 BF16 → W8，第二行 R7 DP2 RR → COST；不同协议。第二行改善尾延迟但中位延迟上升。' if zh else 'First row: R6 TP2 BF16 → W8. Second: R7 DP2 RR → COST; different protocols. The second row improves tails while medians increase.')+' '+wl_multi[1 if zh else 0]+'\n\n'+pathlink(path,M+'/docs/latency_benchmark.md','完整 TP/DP/PP 对照与矩阵' if zh else 'Full TP/DP/PP latency evidence')+'\n'
        readmes[path]=replace_block(old,block,anchor)
    out.update(readmes)
    # Validate generated Markdown links, including links to files created in this plan.
    for path,body in out.items():
        if not path.endswith('.md'): continue
        # Existing README links are governed by the original repository; validate only added blocks.
        if path in readmes: body=body.split(BEGIN,1)[1].split(END,1)[0]
        for ref in re.findall(r'\]\(([^)]+)\)',body):
            if '://' in ref or ref.startswith('#'):continue
            resolved=(root/Path(path).parent/ref.split('#',1)[0]).resolve()
            if not resolved.is_relative_to(root): fail('Link outside repo: '+ref)
            if str(resolved.relative_to(root)) not in out and not resolved.exists():fail('Broken link: '+path+' -> '+ref)
    # Normalize every generated text file to exactly one trailing newline (no blank line at EOF).
    out={p:(b.rstrip('\n')+'\n') for p,b in out.items()}
    return out,set(readmes)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--repo',required=True);g=ap.add_mutually_exclusive_group();g.add_argument('--apply',action='store_true');g.add_argument('--check',action='store_true');args=ap.parse_args()
    root=Path(args.repo).resolve(); actual=Path(git(root,'rev-parse','--show-toplevel').decode().strip()).resolve()
    if root!=actual: fail('Pass repository root, not a subdirectory')
    remote=git(root,'remote','get-url','origin').decode().strip()
    if not re.search(r'github\.com[:/]zhuzhule2331/llm-serving-performance-lab(?:\.git)?/?$',remote,re.I):fail('Unexpected origin; refusing to modify another repository')
    if args.apply and git(root,'status','--porcelain','--untracked-files=all').strip():fail('Working tree is not clean. Commit/stash your own changes first; do not extract into repo.')
    d,meta=load(root);out,readmes=plan(root,d,meta)
    changed=[]
    for path,body in out.items():
        p=root/path
        if not p.resolve().is_relative_to(root) or p.is_symlink():fail('Unsafe destination: '+path)
        if p.exists() and p.read_text(encoding='utf-8')==body:continue
        if p.exists() and path not in readmes and args.apply:
            # Refresh a previously committed generated file, but never overwrite local edits.
            try: head=git(root,'show','HEAD:'+path)
            except subprocess.CalledProcessError: fail('Refusing to overwrite untracked existing generated file: '+path)
            if p.read_bytes()!=head: fail('Refusing to overwrite locally modified generated file: '+path)
        changed.append(path)
    print(f'PASS pinned source blobs ({len(meta)}); planned views {len(out)}; differences {len(changed)}')
    for path in changed:print(('UPDATE ' if (root/path).exists() else 'ADD    ')+path)
    if args.check:
        if changed: fail('Published views differ or are absent')
        print('PASS generated views and README links');return
    if not args.apply: print('DRY RUN ONLY; use --apply to write. No git commit or push.');return
    # Every path has been validated before writing. Individual atomic replacement; no source changes.
    originals={p:(root/p).read_bytes() if (root/p).exists() else None for p in changed}; written=[]
    try:
        for path in changed:
            p=root/path;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.latency-tmp')
            if tmp.exists():fail('Temporary path exists: '+str(tmp))
            try:
                with tmp.open('xb') as fobj:fobj.write(out[path].encode('utf-8'))
                os.replace(tmp,p);written.append(path)
            finally:
                if tmp.exists():tmp.unlink()
    except Exception:
        for path in reversed(written):
            p=root/path;b=originals[path]
            if b is None:p.unlink()
            else:p.write_bytes(b)
        raise
    print('PASS written; inspect git diff, run --check and existing CPU audits before commit. No push performed.')

if __name__=='__main__':
    try: main()
    except (RuntimeError,ValueError,KeyError,AssertionError,OSError,subprocess.CalledProcessError) as e:
        print('ERROR:',e,file=sys.stderr);sys.exit(1)
