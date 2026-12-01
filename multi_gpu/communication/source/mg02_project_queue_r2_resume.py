# HISTORICAL MG02 SOURCE GENERATOR — NOT A COMPLETE FINAL KERNEL.
# Original mg02_project_queue_r2_resume.py SHA256 80bb7743c3e92bd6a8765a7690d52fc4f11ced46ee261c445ed25bccb5c99f2b.
# It patches a private custom.cu/watch.py baseline that is not present here.
# Public copy: server result paths redacted; no GPU run is claimed.
import csv, fcntl, hashlib, json, math, os, re, shutil, signal, statistics as st, subprocess as sp, sys, tarfile, time, traceback
from pathlib import Path

ROOT, OUT = map(lambda s: Path(s).resolve(), sys.argv[1:3])
PY = sys.executable
NVCC = Path('/usr/local/cuda-12.6/bin/nvcc')
SIZES = (8192,32768,262144,1048576)
CASES = [(b,n) for b in SIZES for n in (1,16)]
GATES=('FUSE_GATE',)
INDEPENDENT=('FUSE','CE_PUBLISH')
PLAN=[('JOINT_V2',5,120),('ENDURANCE_V2',5,160),('NCCL_PAIR',3,100)]
records = {name: dict(task=name,state='PENDING',candidates=0,seconds=0,reason='') for name,_,_ in PLAN}
chosen = {}; fatal = ''; current = None
DEADLINE=time.monotonic()+5400

def atomic(path, content):
    tmp=path.with_name(path.name+'.tmp'); tmp.write_text(content); tmp.replace(path)
def save():
    tmp=OUT/'tasks.csv.tmp'
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(next(iter(records.values()))));w.writeheader();w.writerows(records.values())
    tmp.replace(OUT/'tasks.csv')
    atomic(OUT/'selection.json',json.dumps(chosen,indent=2)+'\n')
def status(state):
    atomic(OUT/'state.json',json.dumps(dict(state=state,current=current,pid=os.getpid(),reason=fatal,updated=time.strftime('%F %T')),indent=2)+'\n');save()
def stop_requested():return (OUT/'STOP_REQUEST').exists()
def log(*a):print(time.strftime('%F %T'),*a,flush=True)
def rep(s,a,b):
    if s.count(a)!=1:raise ValueError(('PATCH_ANCHOR',a,s.count(a)))
    return s.replace(a,b,1)
def hashfiles(d, names):
    return ''.join(f'{hashlib.sha256((d/n).read_bytes()).hexdigest()}  {n}\n' for n in names)
def matching(exe):
    result=[]
    for p in Path('/proc').iterdir():
        if p.name.isdecimal():
            try:
                if (p/'exe').resolve(strict=True)==exe:result.append(int(p.name))
            except OSError:pass
    return result
def cleanup(exe):
    for sig in (signal.SIGTERM,signal.SIGKILL):
        for pid in matching(exe):
            try:os.kill(pid,sig)
            except ProcessLookupError:pass
        if matching(exe):time.sleep(1)
    if matching(exe):raise RuntimeError('RESIDUAL_OWN_WORKER')
def command(args, cwd, logfile, limit, exe=None):
    with logfile.open('w') as f:
        p=sp.Popen(list(map(str,args)),cwd=cwd,stdout=f,stderr=sp.STDOUT,start_new_session=True)
        end=time.monotonic()+limit
        try:
            while p.poll() is None:
                if stop_requested():raise InterruptedError('STOP_REQUEST')
                if time.monotonic()>DEADLINE:raise InterruptedError('PROJECT_BUDGET_EXCEEDED')
                if time.monotonic()>end:raise TimeoutError('COMMAND_TIMEOUT')
                time.sleep(.25)
            if p.returncode:raise RuntimeError(f'EXIT_{p.returncode}: {logfile.name}')
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=20)
                except sp.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=5)
            if exe:cleanup(exe)

def policy(b,n):return n>1 and b<=262144

def config(name):
    # (publish block width: 0=scalar, reduce vector width: 0=scalar, wait kind)
    c={'REDUCE2':(0,2,0),'REDUCE8':(0,8,0),'PUBLISH64':(64,0,0),'POLL_STREAM':(0,0,1),'POLL_EVENT':(0,0,2),'POLL_SLEEP':(0,0,3)}
    if name in ('GATE_SINGLE','GATE_DOUBLE'):return {f'{b}:{n}':(0,0,0) for b,n in CASES}
    if name in c:return {f'{b}:{n}':c[name] for b,n in CASES}
    return {f'{b}:{n}':tuple(chosen.get(f'{b}:{n}',[0,0,0])) for b,n in CASES}

KERNEL=r'''
__device__ unsigned add_pair(unsigned a,unsigned b){
    unsigned lo=__bfloat16_as_ushort(__float2bfloat16_rn(__bfloat162float(__ushort_as_bfloat16(a&65535u))+__bfloat162float(__ushort_as_bfloat16(b&65535u))));
    unsigned hi=__bfloat16_as_ushort(__float2bfloat16_rn(__bfloat162float(__ushort_as_bfloat16(a>>16))+__bfloat162float(__ushort_as_bfloat16(b>>16))));
    return lo|(hi<<16);
}
template<int W> __global__ void reduce_vec(B* x,const B* peer,size_t n){
    size_t k=blockIdx.x*size_t(blockDim.x)+threadIdx.x,i=k*W;
    if(i>=n)return;
    if(n-i>=W){
        if constexpr(W==2){
            auto d=reinterpret_cast<unsigned*>(x);auto p=reinterpret_cast<const unsigned*>(peer);
            d[k]=add_pair(d[k],p[k]);
        }else{
            auto d=reinterpret_cast<uint4*>(x);auto p=reinterpret_cast<const uint4*>(peer);
            uint4 a=d[k],b=p[k];d[k]=make_uint4(add_pair(a.x,b.x),add_pair(a.y,b.y),add_pair(a.z,b.z),add_pair(a.w,b.w));
        }
    }else for(size_t j=i;j<n;j++)x[j]=__float2bfloat16_rn(__bfloat162float(x[j])+__bfloat162float(peer[j]));
}
static uint16_t rnd_b(float x){uint32_t u;std::memcpy(&u,&x,4);return uint16_t((u+0x7fffu+((u>>16)&1u))>>16);}
static float from_b(uint16_t x){uint32_t u=uint32_t(x)<<16;float f;std::memcpy(&f,&u,4);return f;}
static uint16_t seed_b(size_t i,int rank,int epoch){uint32_t v=val(i,11u+rank+7u*epoch);return uint16_t(0x3d80u+(v%1024u));}
'''

def prepare_r1(base,d,name,reps,blocks):
    s=(base/'custom.cu').read_text();w=(base/'watch.py').read_text();cfg=config(name)
    joint=name in ('JOINT_V1','ENDURANCE')
    s=rep(s,'uint16_t bits(float x)',KERNEL+'\nuint16_t bits(float x)')
    s=rep(s,'    auto run=[&]','    cudaEvent_t wait_event;CU(cudaEventCreateWithFlags(&wait_event,cudaEventDisableTiming));\n    auto run=[&]')
    s=rep(s,'        const bool db=stress || (steps>1 && bytes<=262144);','        const bool db=stress || ('+('vec && ' if joint else '')+'steps>1 && bytes<=262144);')
    if name=='GATE_SINGLE':
        s=rep(s,'const bool db=stress || (steps>1 && bytes<=262144);','const bool db=!stress && (steps>1 && bytes<=262144);')
    # Candidate configuration is compiled into the executable; stress uses the widest selected mode.
    stress_cfg=tuple(max(v[i] for v in cfg.values()) for i in range(3))
    cases='\n'.join(f'            if(bytes=={b}u && steps=={n}){{pub={cfg[f"{b}:{n}"][0]};red={cfg[f"{b}:{n}"][1]};wait_kind={cfg[f"{b}:{n}"][2]};}}' for b,n in CASES)
    code=f'''        int pub=0,red=0,wait_kind=0;
        if(vec){{
{cases}
            if(stress){{pub={stress_cfg[0]};red={stress_cfg[1]};wait_kind={stress_cfg[2]};}}
        }}
        auto finish=[&](){{
            if(wait_kind==0){{sync();return;}}
            CU(cudaGetLastError());
            if(wait_kind==2)CU(cudaEventRecord(wait_event,stream));
            for(;;){{
                auto rc=wait_kind==2?cudaEventQuery(wait_event):cudaStreamQuery(stream);
                if(rc==cudaSuccess)break;
                REQ(rc==cudaErrorNotReady);
                if(wait_kind==3)std::this_thread::sleep_for(std::chrono::microseconds(5));
                else std::this_thread::yield();
            }}
        }};'''
    s=rep(s,'        unsigned vblocks=(n+2047)/2048;',code)
    s=rep(s,'CU(cudaMemcpy(x+n,&sentinel,sizeof(sentinel),cudaMemcpyHostToDevice));','CU(cudaMemcpyAsync(x+n,&sentinel,sizeof(sentinel),cudaMemcpyHostToDevice,stream));sync();')
    s=rep(s,'        init_b<<<blocks,256,0,stream>>>(x,n,rank,shift);sync();barrier();','''        std::vector<uint16_t> random_input;
        if(stress){
            random_input.resize(n);
            for(size_t i=0;i<n;i++)random_input[i]=seed_b(i,rank,epoch);
            std::cout<<"STRESS_BEGIN rank="<<rank<<" bytes="<<bytes<<" steps="<<steps<<" epoch="<<epoch<<" db="<<db<<" pub="<<pub<<" red="<<red<<" wait="<<wait_kind<<std::endl;
            CU(cudaMemcpyAsync(x,random_input.data(),bytes,cudaMemcpyHostToDevice,stream));
            sync();
            CU(cudaMemcpyAsync(out.data(),x,bytes,cudaMemcpyDeviceToHost,stream));sync();
            for(size_t i=0;i<n;i++)if(out[i]!=random_input[i]){
                std::cerr<<"INPUT_MISMATCH rank="<<rank<<" bytes="<<bytes<<" steps="<<steps<<" epoch="<<epoch<<" index="<<i<<" got="<<out[i]<<" want="<<random_input[i]<<std::endl;
                REQ(out[i]==random_input[i]);
            }
            std::cout<<"INPUT_PASS rank="<<rank<<" bytes="<<bytes<<" steps="<<steps<<" epoch="<<epoch<<std::endl;
        }else init_b<<<blocks,256,0,stream>>>(x,n,rank,shift);
        sync();barrier();''')
    s=rep(s,'            if(vec)cp_vec<<<vblocks,256,0,stream>>>(dst,x,n);\n            else cp<<<blocks,256,0,stream>>>(dst,x,n);\n            sync();barrier();','''            if(pub)cp_vec<<<(n+8*pub-1)/(8*pub),pub,0,stream>>>(dst,x,n);
            else cp<<<blocks,256,0,stream>>>(dst,x,n);
            finish();barrier();''')
    s=rep(s,'            reduce_b<<<blocks,256,0,stream>>>(x,src,n);sync();','''            if(red==2)reduce_vec<2><<<(n+511)/512,256,0,stream>>>(x,src,n);
            else if(red==8)reduce_vec<8><<<(n+2047)/2048,256,0,stream>>>(x,src,n);
            else reduce_b<<<blocks,256,0,stream>>>(x,src,n);
            finish();''')
    s=rep(s,'        for(size_t i=0;i<n;i++)REQ(out[i]==bits(float((2*(i%7)+3+2*shift)*(1u<<(steps-1)))));','''        for(size_t i=0;i<n;i++){
            uint16_t want;
            if(stress){
                want=rnd_b(from_b(seed_b(i,0,epoch))+from_b(seed_b(i,1,epoch)));
                for(int j=1;j<steps;j++)want=rnd_b(2.0f*from_b(want));
            }else want=bits(float((2*(i%7)+3+2*shift)*(1u<<(steps-1))));
            if(out[i]!=want){
                std::cerr<<"REDUCE_MISMATCH rank="<<rank<<" bytes="<<bytes<<" steps="<<steps<<" epoch="<<epoch<<" stress="<<stress<<" db="<<db<<" pub="<<pub<<" red="<<red<<" wait="<<wait_kind<<" index="<<i<<" got="<<out[i]<<" want="<<want<<" seed0="<<seed_b(i,0,epoch)<<" seed1="<<seed_b(i,1,epoch)<<std::endl;
                REQ(out[i]==want);
            }
        }''')
    s=rep(s,'sample<60','sample<'+str(reps))
    s=rep(s,'    barrier();CU(cudaFree(local))','    CU(cudaEventDestroy(wait_event));\n    barrier();CU(cudaFree(local))')
    # setup/teardown 68; 52 stress cases; each run includes an untimed reset barrier
    expected=68+2*4*sum(n+2 for n in (3,5,17))+7*2*sum(n+2 for n in (3,5))
    if name=='GATE_SINGLE':expected+=2*4*sum(n-1 for n in (3,5,17))+7*2*sum(n-1 for n in (3,5))
    for b,n in CASES:
        for mode in (0,1):expected+=(reps+10)*(n+2 if policy(b,n) and (not joint or mode) else 2*n+1)
    w=rep(w,"==960","=="+str(16*reps));w=rep(w,'barriers=14344','barriers='+str(expected));w=rep(w,'MG02LVEC1_BLOCK_PASS','PROJECT_BLOCK_PASS');w=rep(w,'assert raw()-start<90','assert raw()-start<180')
    compile(w,'watch.py','exec');(d/'custom.cu').write_text(s);(d/'watch.py').write_text(w)
    atomic(d/'config.json',json.dumps(dict(name=name,reps=reps,blocks=blocks,config=cfg,stress_config=stress_cfg,barriers=expected,joint=joint),indent=2)+'\n')
    atomic(d/'source_sha256.txt',hashfiles(d,['custom.cu','watch.py','config.json']))
    log('PATCH_PASS',name,'barriers',expected)

def quant(x):return sorted(x)[math.ceil(.95*len(x))-1]
def audit(d,name,reps,blocks):
    raw=[];rows=[]
    cfg=json.loads((d/'config.json').read_text())
    keys={(b,n,i,m) for b,n in CASES for i in range(reps) for m in ('scalar','vector')}
    for k in range(1,blocks+1):
        z=[];bd=d/f'block{k}'
        assert 'PROJECT_BLOCK_PASS' in (bd/'controller.log').read_text()
        for rank in (0,1):
            r={}
            for line in (bd/f'rank{rank}.log').read_text().splitlines():
                if not line.startswith('SAMPLE '):continue
                rr,b,n,i,pos,m,t0,t1,bar=line[7:].split(',');rr,b,n,i,pos,t0,t1,bar=map(int,(rr,b,n,i,pos,t0,t1,bar));key=b,n,i,m
                assert rr==rank and key in keys and key not in r and t1>t0
                assert pos==int((m=='vector')==(i%2==0))
                assert bar==timed_bar(cfg['cases'][f'{b}:{n}'][int(m=='vector')],n)
                r[key]=(t0,t1);raw.append((k,rank,b,n,i,pos,m,t0,t1,bar,(t1-t0)/1000/n))
            assert set(r)==keys
            for b,n in CASES:
                for i in range(reps):
                    a,c=('vector','scalar') if i%2 else ('scalar','vector')
                    assert r[b,n,i,a][1]<=r[b,n,i,c][0]
            z.append(r)
        for b,n in CASES:
            def times(m):return [max(r[b,n,i,m][1]-r[b,n,i,m][0] for r in z)/1000/n for i in range(reps)]
            a,c=times('scalar'),times('vector')
            def envelope(m):return [(max(r[b,n,i,m][1] for r in z)-min(r[b,n,i,m][0] for r in z))/1000/n for i in range(reps)]
            ea,ec=envelope('scalar'),envelope('vector');rows.append(dict(base_envelope_p50=st.median(ea),test_envelope_p50=st.median(ec),base_envelope_p95=quant(ea),test_envelope_p95=quant(ec),block=k,bytes=b,steps=n,base_p50=st.median(a),test_p50=st.median(c),base_p95=quant(a),test_p95=quant(c),speedup=st.median(a)/st.median(c),tail_ratio=quant(c)/quant(a),wins=sum(y<x for x,y in zip(a,c))))
    assert len(raw)==blocks*32*reps
    summary=[]
    for b,n in CASES:
        r=[x for x in rows if (x['bytes'],x['steps'])==(b,n)]
        q=dict(bytes=b,steps=n,**{key:round(st.median(x[key] for x in r),4) for key in ('base_p50','test_p50','base_p95','test_p95','speedup','base_envelope_p50','test_envelope_p50','base_envelope_p95','test_envelope_p95')})
        q.update(min_speedup=round(min(x['speedup'] for x in r),4),max_tail_ratio=round(max(x['tail_ratio'] for x in r),4),min_wins=min(x['wins'] for x in r),candidate=int(cfg['cases'][f'{b}:{n}'][0]!=cfg['cases'][f'{b}:{n}'][1] and all(x['speedup']>=1.05 and x['tail_ratio']<=1.10 and x['wins']>=math.ceil(.75*reps) for x in r)))
        summary.append(q)
    with (d/'raw.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('block rank bytes steps sample position mode start_ns end_ns barriers wall_us'.split());w.writerows(raw)
    for fn,data in [('block_summary.csv',rows),('summary.csv',summary)]:
        with (d/fn).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    return summary


# mode tuple = (double buffer, fused reduce+publish, copy-engine publish, NCCL)
LIB=Path.home()/'llm/.venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2'
LIB_HASH='19d9851b65feef08fb78280ffc0d3e9067d23bc1c637e4c93e3a6dd6e20b06e6'
NCCL_ENV={'NCCL_ALGO':'Ring','NCCL_PROTO':'Simple','NCCL_BUFFSIZE':'8388608','NCCL_CUMEM_ENABLE':'0','NCCL_CUMEM_HOST_ENABLE':'0','NCCL_IB_DISABLE':'1','NCCL_MAX_NCHANNELS':'4','NCCL_MIN_NCHANNELS':'4','NCCL_NET':'Socket','NCCL_P2P_DISABLE':'1','NCCL_SHM_DISABLE':'0','NCCL_SHM_LOCALITY':'2','NCCL_SHM_MEMCPY_MODE':'1','NCCL_SHM_USE_CUDA_MEMCPY':'0','NCCL_SOCKET_IFNAME':'lo','NCCL_DEBUG':'INFO','NCCL_DEBUG_SUBSYS':'INIT,ENV,GRAPH,SHM,NET'}
def timed_bar(mode,n):
    db,fuse,ce,nc=mode
    return 0 if nc else n+1 if db else 2*n

def modes(name,b,n):
    normal=(int(policy(b,n)),0,0,0)
    if name in ('FUSE','FUSE_GATE'):
        return [(int(n>1),0,0,0),(int(n>1),int(n>1),0,0)]
    if name=='CE_PUBLISH':return [normal,(normal[0],0,1,0)]
    selected=chosen.get(f'{b}:{n}',list(normal))
    if name=='JOINT_DELTA':return [normal,selected]
    if name in ('JOINT_V2','ENDURANCE_V2'):return [(0,0,0,0),selected]
    if name=='NCCL_PAIR':return [selected,(0,0,0,1)]
    raise ValueError(name)

def prepare(base,d,name,reps,blocks):
    # Reuse verified R1 random reference and data upload. No R1 vector/polling config.
    prepare_r1(base,d,'GATE_DOUBLE',reps,blocks)
    cfg={f'{b}:{n}':modes(name,b,n) for b,n in CASES}
    # Stress tests always target candidate. For JOINT, independently stress any selected features.
    stress=(1,int(name in ('FUSE','FUSE_GATE') or (name in ('JOINT_DELTA','JOINT_V2','ENDURANCE_V2') and any(v[1][1] for v in cfg.values()))),int(name=='CE_PUBLISH' or (name in ('JOINT_DELTA','JOINT_V2','ENDURANCE_V2') and any(v[1][2] for v in cfg.values()))),int(name=='NCCL_PAIR'))
    if stress[3]:stress=(0,0,0,1)
    s=(d/'custom.cu').read_text();w=(d/'watch.py').read_text()
    s=rep(s,'uint16_t bits(float x)',r'''__global__ void fused_reduce_publish(B* x,const B* peer,B* next,size_t n){
        size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;
        if(i<n){B y=__float2bfloat16_rn(__bfloat162float(x[i])+__bfloat162float(peer[i]));x[i]=y;next[i]=y;}
    }
    uint16_t bits(float x)''')
    s=rep(s,'const bool db=stress || (steps>1 && bytes<=262144);','''bool db=false,fuse=false,ce=false,nc=false;
        auto mode=[&](int a0,int a1,int a2,int a3){db=a0;fuse=a1;ce=a2;nc=a3;};''')
    lines=[]
    for b,n in CASES:
        a,c=cfg[f'{b}:{n}'];v=lambda t:','.join(map(str,t))
        lines.append(f'        if(bytes=={b}u && steps=={n}){{if(vec)mode({v(c)});else mode({v(a)});}}')
    lines.append('        if(stress)mode('+','.join(map(str,stress))+');')
    s=rep(s,'        size_t n=bytes/sizeof(B);unsigned blocks=(n+255)/256;\n        auto x=static_cast<B*>(local);', '\n'.join(lines)+'\n        REQ(!fuse || db);\n        size_t n=bytes/sizeof(B);unsigned blocks=(n+255)/256;\n        auto x=static_cast<B*>(local);')
    # D2H result read has explicit same-stream ordering, matching repaired H2D.
    a=s.index('        uint32_t before=seq;auto t0=ns();');b=s.index('        CU(cudaMemcpy(out.data(),x,bytes,cudaMemcpyDeviceToHost));',a)
    nc_code='REQ(!nc);' if name!='NCCL_PAIR' else '''if(nc){
            for(int j=0;j<steps;j++)NC(ncclAllReduce(x,x,n,ncclBfloat16,ncclSum,comm,stream));
            sync();
        }else'''
    body=r'''        auto publish=[&](int bank){
            size_t offset=(2*bank+rank)*S+G;
            if(ce)CU(cudaMemcpyAsync(h+offset,x,bytes,cudaMemcpyDeviceToHost,stream));
            else cp<<<blocks,256,0,stream>>>(reinterpret_cast<B*>(a+offset),x,n);
            sync();barrier();
        };
        uint32_t before=seq;auto t0=ns();
        NCCL_BRANCH
        if(fuse){
            publish(0);
            for(int j=0;j<steps;j++){
                int bank=j%2;
                auto src=reinterpret_cast<B*>(a+(2*bank+1-rank)*S+G);
                if(stress && rank==(j+epoch)%2)std::this_thread::sleep_for(std::chrono::microseconds(200));
                if(j+1<steps){
                    auto next=reinterpret_cast<B*>(a+(2*(1-bank)+rank)*S+G);
                    fused_reduce_publish<<<blocks,256,0,stream>>>(x,src,next,n);
                }else reduce_b<<<blocks,256,0,stream>>>(x,src,n);
                sync();barrier();
            }
        }else{
            for(int j=0;j<steps;j++){
                int bank=db?(j%2):0;
                publish(bank);
                auto src=reinterpret_cast<B*>(a+(2*bank+1-rank)*S+G);
                if(stress && rank==(j+epoch)%2)std::this_thread::sleep_for(std::chrono::microseconds(200));
                reduce_b<<<blocks,256,0,stream>>>(x,src,n);sync();
                if(!db || j==steps-1)barrier();
            }
        }
        auto t1=ns();uint32_t count=seq-before;
        REQ(count==uint32_t(nc?0:db?steps+1:2*steps));
'''.replace('NCCL_BRANCH',nc_code)
    s=s[:a]+body+s[b:]
    s=rep(s,'\n        CU(cudaMemcpy(out.data(),x,bytes,cudaMemcpyDeviceToHost));','\n        CU(cudaMemcpyAsync(out.data(),x,bytes,cudaMemcpyDeviceToHost,stream));sync();')
    s=rep(s,'<<" db="<<db<<" pub="<<pub<<" red="<<red<<" wait="<<wait_kind','<<" db="<<db<<" fuse="<<fuse<<" ce="<<ce<<" nc="<<nc') if s.count('<<" db="<<db<<" pub="<<pub<<" red="<<red<<" wait="<<wait_kind')==1 else s.replace('<<" db="<<db<<" pub="<<pub<<" red="<<red<<" wait="<<wait_kind','<<" db="<<db<<" fuse="<<fuse<<" ce="<<ce<<" nc="<<nc')
    if name=='NCCL_PAIR':
        s=rep(s,'#include <cuda_runtime.h>','#include <cuda_runtime.h>\n#include <nccl.h>\n#define NC(x) do{auto nr=(x);if(nr!=ncclSuccess){std::cerr<<#x<<": "<<ncclGetErrorString(nr)<<std::endl;std::exit(7);}}while(0)')
        s=rep(s,'    auto ns=[]()',r'''    ncclUniqueId id{};int version=0;NC(ncclGetVersion(&version));REQ(version==22907 && NCCL_VERSION_CODE==version);
    if(rank==0){NC(ncclGetUniqueId(&id));REQ(send(sock,&id,sizeof(id),MSG_NOSIGNAL)==sizeof(id));}
    else REQ(recv(sock,&id,sizeof(id),0)==sizeof(id));
    ncclComm_t comm;NC(ncclCommInitRank(&comm,2,id,rank));
    std::cout<<"NCCL_INIT_PASS rank="<<rank<<" version="<<version<<std::endl;
    auto ns=[]()''')
        s=rep(s,'    CU(cudaEventDestroy(wait_event));','    barrier();NC(ncclCommDestroy(comm));\n    CU(cudaEventDestroy(wait_event));')
        w=rep(w,"    start=raw()", "    env={k:v for k,v in env.items() if not k.startswith('NCCL_')}\n    env.update("+repr(NCCL_ENV)+")\n    (out/'nccl_env.json').write_text(__import__('json').dumps({k:v for k,v in env.items() if k.startswith('NCCL_')},indent=2))\n    start=raw()")
    expected=68+int(name=='NCCL_PAIR')
    expected+=2*4*sum(1+timed_bar(stress,n) for n in (3,5,17))+7*2*sum(1+timed_bar(stress,n) for n in (3,5))
    expected+=(reps+10)*sum(1+timed_bar(m,n) for b,n in CASES for m in cfg[f'{b}:{n}'])
    w,count=re.subn(r'barriers=\d+\' in t',f"barriers={expected}' in t",w);assert count==1
    # Wait for unrelated workload to finish, without changing admission thresholds.
    w=rep(w,'stable=0; deadline=raw()+240','stable=0; deadline=raw()+900')
    w=rep(w,"    assert not active,('OTHER_EXPERIMENT',active)\n    assert all(int(r[2])<=lim for r,lim in zip(rr,(512,1800))) and all(int(r[3])<=10 for r in rr),'GPU_NOT_IDLE'",'''    busy=bool(active) or not (all(int(r[2])<=lim for r,lim in zip(rr,(512,1800))) and all(int(r[3])<=10 for r in rr))
    if busy:
        print('WAIT_GPU_IDLE',rr,'OTHER_EXPERIMENT',active,flush=True)
        stable=0
        assert raw()<deadline,'GPU_NOT_IDLE_TIMEOUT'
        time.sleep(5)
        continue''')
    compile(w,'watch.py','exec');(d/'watch.py').write_text(w);(d/'custom.cu').write_text(s)
    atomic(d/'config.json',json.dumps(dict(name=name,reps=reps,blocks=blocks,cases=cfg,stress=stress,barriers=expected,mode_labels={'scalar':'baseline','vector':'candidate'}),indent=2)+'\n')
    atomic(d/'source_sha256.txt',hashfiles(d,['custom.cu','watch.py','config.json']))
    log('PATCH_R2_PASS',name,'barriers',expected)

def main():
    global current,fatal
    for label,args in [('gpu',['nvidia-smi']),('compute_apps',['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv'])]:
        try:command(args,ROOT,OUT/('initial_'+label+'.log'),15)
        except Exception as e:log('OPTIONAL_DIAGNOSTIC',label,str(e))
    base=Path((ROOT/'results/mg02lvec1_latest.path').read_text().strip()).resolve()
    oldrun=Path('<SERVER_RESULTS>/mg02_project_queue_r1_20261129_080458_wy14u7')
    assert (oldrun/'DONE').read_text().strip()=='COMPLETE'
    assert sum(int(r['candidate']) for r in csv.DictReader((oldrun/'ENDURANCE/summary.csv').open()))==3
    command(['sha256sum','-c','artifact_sha256.txt'],oldrun/'ENDURANCE',OUT/'r1_audit.log',90)
    command(['sha256sum','-c','artifact_sha256.txt'],base,OUT/'baseline_audit.log',90)
    atomic(OUT/'baseline.path',str(base)+'\n');atomic(OUT/'r1.path',str(oldrun)+'\n')
    parent=ROOT/'results/mg02_project_queue_r2_20261129_083119_8hDUfU'
    assert (parent/'DONE').read_text().strip()=='COMPLETE_WITH_FAILURES'
    states={r['task']:r for r in csv.DictReader((parent/'tasks.csv').open())}
    for name,expected in [('FUSE_GATE','PASS'),('FUSE','PASS'),('CE_PUBLISH','NO_GAIN'),('JOINT_DELTA','PASS')]:
        assert states[name]['state']==expected,(name,states[name])
        command(['sha256sum','-c','artifact_sha256.txt'],parent/name,OUT/(name+'_inherited_audit.log'),120)
    delta=parent/'JOINT_DELTA'
    cfg=json.loads((delta/'config.json').read_text())
    assert cfg['reps']==100 and cfg['blocks']==3
    rows=list(csv.DictReader((delta/'summary.csv').open()))
    assert len(rows)==8 and {(int(r['bytes']),int(r['steps'])) for r in rows}==set(CASES)
    for r in rows:
        b,n=int(r['bytes']),int(r['steps']);key=f'{b}:{n}'
        normal=[int(policy(b,n)),0,0,0]
        a,c=cfg['cases'][key]
        assert a==normal
        if n==16:
            assert c==[1,1,0,0] and int(r['candidate'])==1
            assert float(r['min_speedup'])>=1.05 and float(r['max_tail_ratio'])<=1.10 and int(r['min_wins'])>=75
            chosen[key]=c
        else:
            assert c==normal and int(r['candidate'])==0
            chosen[key]=normal
    atomic(OUT/'r2_parent.path',str(parent)+'\n')
    atomic(OUT/'inherited_policy.json',json.dumps(chosen,indent=2)+'\n')
    status('RUNNING')
    log('INHERITED_EVIDENCE_PASS',parent)
    results={}
    for name,blocks,reps in PLAN:
        current=name;rec=records[name];d=OUT/name;d.mkdir();start=time.monotonic()
        if stop_requested() or time.monotonic()>DEADLINE:fatal=fatal or 'STOP_OR_BUDGET'
        if fatal:rec.update(state='SKIPPED',reason=fatal);status('RUNNING');continue
        if name=='ENDURANCE_V2':
            accepted={(r['bytes'],r['steps']) for r in results.get('JOINT_V2',[]) if r['candidate']}
            if not accepted:rec.update(state='SKIPPED',reason='NO_JOINT_CANDIDATE');status('RUNNING');continue
            for b,n in CASES:
                if (b,n) not in accepted:chosen[f'{b}:{n}']=[int(policy(b,n)),0,0,0]
            atomic(OUT/'endurance_input_policy.json',json.dumps(chosen,indent=2)+'\n')
        if name=='NCCL_PAIR':
            if not LIB.is_file() or not (LIB.parent.parent/'include/nccl.h').is_file():rec.update(state='SKIPPED',reason='NCCL_PREREQUISITE');status('RUNNING');continue
            with LIB.open('rb') as f:ok=hashlib.file_digest(f,'sha256').hexdigest()==LIB_HASH
            if not ok:rec.update(state='SKIPPED',reason='NCCL_HASH_CHANGED');status('RUNNING');continue
            # Do not promote unvalidated joint selections; fallback to established R1 policy per case.
            accepted={(r['bytes'],r['steps']) for r in results.get('ENDURANCE_V2',[]) if r['candidate']}
            for b,n in CASES:
                if (b,n) not in accepted:chosen[f'{b}:{n}']=[int(policy(b,n)),0,0,0]
            atomic(OUT/'nccl_custom_policy.json',json.dumps(chosen,indent=2)+'\n')
        rec['state']='RUNNING';status('RUNNING');log('START',name)
        try:
            prepare(base,d,name,reps,blocks)
            args=[NVCC,'-O3','-std=c++17','-arch=sm_86','-Xcompiler=-pthread']
            if name=='NCCL_PAIR':args+=['-I'+str(LIB.parent.parent/'include'),'-L'+str(LIB.parent),'-Xlinker=-l:libnccl.so.2','-Xlinker=-rpath','-Xlinker='+str(LIB.parent)]
            command(args+[d/'custom.cu','-o',d/'custom'],d,d/'build.log',180)
            command(['ldd',d/'custom'],d,d/'ldd.txt',20)
            ldd=(d/'ldd.txt').read_text();assert 'not found' not in ldd and 'libtorch' not in ldd
            if name=='NCCL_PAIR':assert str(LIB) in ldd
            else:assert 'libnccl' not in ldd
            dump=NVCC.with_name('cuobjdump')
            if dump.is_file():
                try:command([dump,'--dump-sass',d/'custom'],d,d/'custom.sass',30)
                except Exception as e:log('OPTIONAL_SASS',name,str(e))
            for k in range(1,blocks+1):
                bd=d/f'block{k}';bd.mkdir();exe=bd/'custom';shutil.copy2(d/'custom',exe)
                log(name,'BLOCK',k,'/',blocks);command([PY,'-u',d/'watch.py',bd],d,bd/'controller.log',1200,exe)
                for rank in (0,1):
                    t=(bd/f'rank{rank}.log').read_text();assert sum(l.startswith('INPUT_PASS ') for l in t.splitlines())==52
                    assert 'INPUT_MISMATCH' not in t and 'REDUCE_MISMATCH' not in t
                    if name=='NCCL_PAIR':assert f'NCCL_INIT_PASS rank={rank} version=22907' in t
                if name=='NCCL_PAIR':
                    t='\n'.join((bd/f'rank{r}.log').read_text() for r in (0,1))
                    links=set(re.findall(r'Channel\s+(\d+)\s*:\s*(\d+)\[\d+\]\s*->\s*(\d+)\[\d+\]\s*via SHM/direct/direct',t))
                    atomic(bd/'transport.json',json.dumps({'links':sorted(links),'all_8':links=={(str(c),str(r),str(1-r)) for c in range(4) for r in (0,1)}},indent=2)+'\n')
                    assert 'via NET/' not in t,'UNEXPECTED_NET_TRANSPORT'
                    assert links=={(str(c),str(r),str(1-r)) for c in range(4) for r in (0,1)},'SHM_DIRECT_LINKS_UNVERIFIED'
            rs=audit(d,name,reps,blocks);results[name]=rs;count=sum(r['candidate'] for r in rs)
            rec.update(state='PASS' if count else 'NO_GAIN',candidates=count)
            if name=='FUSE_GATE':rec.update(state='PASS',candidates=0,reason='CORRECTNESS_ONLY')
            if name=='NCCL_PAIR':rec.update(state='PASS',reason='BASE_CUSTOM_TEST_NCCL; CANDIDATES_MEAN_NCCL_FASTER')
        except Exception as e:
            detail=str(e);(d/'error.txt').write_text(traceback.format_exc())
            for p in d.glob('block*/controller.log'):
                t=p.read_text(errors='replace')
                for ranklog in sorted(p.parent.glob('rank*.log')):
                    with (d/'error.txt').open('a') as f:f.write('\n'+str(ranklog)+'\n'+'\n'.join(ranklog.read_text(errors='replace').splitlines()[-20:])+'\n')
                if 'THERMAL_STOP' in t or 'RESIDUAL_OWN_WORKER' in t or ('nvidia-smi' in t and ('TimeoutExpired' in t or 'CalledProcessError' in t)):fatal='GPU_SAFETY_STOP'
                if ('GPU_NOT_IDLE_TIMEOUT' in t or 'COOLDOWN_TIMEOUT' in t) and not any(p.parent.glob('rank*.log')):detail+=' GPU_PRECONDITION'
            if 'RESIDUAL_OWN_WORKER' in detail:fatal='RESIDUAL_OWN_WORKER'
            if 'INPUT_MISMATCH' in (d/'error.txt').read_text():fatal='COMMON_INPUT_GATE_FAILED'
            if stop_requested() or time.monotonic()>DEADLINE:fatal=fatal or 'STOP_OR_BUDGET'
            rec.update(state='SKIPPED' if 'GPU_PRECONDITION' in detail else 'FAILED',reason=detail)
        finally:
            if name in INDEPENDENT:
                for b,n in CASES:
                    key=f'{b}:{n}';normal=[int(policy(b,n)),0,0,0]
                    f=next((r for r in results.get('FUSE',[]) if n>1 and (r['bytes'],r['steps'])==(b,n) and r['candidate']),None)
                    c=next((r for r in results.get('CE_PUBLISH',[]) if (r['bytes'],r['steps'])==(b,n) and r['candidate']),None)
                    # 1 MiB fusion compared against double buffer, not single: joint must revalidate.
                    chosen[key]=[1,1,int(bool(c)),0] if f else [normal[0],0,int(bool(c)),0]
            if name=='JOINT_DELTA':
                accepted={(r['bytes'],r['steps']) for r in results.get(name,[]) if r['candidate']}
                for b,n in CASES:
                    if (b,n) not in accepted:chosen[f'{b}:{n}']=[int(policy(b,n)),0,0,0]
            if name=='ENDURANCE_V2':
                accepted={(r['bytes'],r['steps']) for r in results.get(name,[]) if r['candidate']}
                for b,n in CASES:
                    if (b,n) not in accepted:chosen[f'{b}:{n}']=[int(policy(b,n)),0,0,0]
            rec['seconds']=round(time.monotonic()-start,1)
            names=[str(p.relative_to(d)) for p in sorted(d.rglob('*')) if p.is_file() and p.name!='artifact_sha256.txt']
            atomic(d/'artifact_sha256.txt',hashfiles(d,names));status('RUNNING');log('END',name,rec['state'],rec['reason'])
    accepted={(r['bytes'],r['steps']) for r in results.get('ENDURANCE_V2',[]) if r['candidate']}
    for b,n in CASES:
        if (b,n) not in accepted:chosen[f'{b}:{n}']=[int(policy(b,n)),0,0,0]
    atomic(OUT/'accepted_policy.json',json.dumps(chosen,indent=2)+'\n')

if __name__=='__main__':
    lock=(ROOT/'results/.mg02_project_queue.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        fatal='ANOTHER_QUEUE_RUNNING'
    else:
        atomic(ROOT/'results/mg02_project_latest.path',str(OUT)+'\n')
        status('RUNNING')
        try:main()
        except Exception:
            fatal=fatal or ('STOP_REQUEST' if stop_requested() else 'SUPERVISOR_ERROR');(OUT/'supervisor_error.txt').write_text(traceback.format_exc())
    finally:
        for r in records.values():
            if r['state'] in ('PENDING','RUNNING'):r.update(state='SKIPPED' if r['state']=='PENDING' else 'FAILED',reason=fatal or 'UNFINISHED')
        current=None
        final='STOPPED' if fatal else ('COMPLETE_WITH_FAILURES' if any(r['state'] in ('FAILED','SKIPPED') for r in records.values() if r['reason'] not in ('NO_SELECTED_KERNEL_OR_WAIT_OR_JOINT_FAILED','NO_JOINT_CANDIDATE','FUSE_GATE_FAILED','NCCL_PREREQUISITE','NCCL_HASH_CHANGED','NO_INCREMENTAL_CANDIDATE')) else 'COMPLETE')
        status(final)
        try:
            with tarfile.open(str(OUT)+'.tar.gz','w:gz') as t:
                for p in sorted(OUT.iterdir()):
                    t.add(p,arcname=OUT.name+'/'+p.name)
            atomic(OUT/'archive.path',str(OUT)+'.tar.gz\n')
        except Exception:(OUT/'archive_error.txt').write_text(traceback.format_exc())
        atomic(OUT/'DONE',final+'\n');log('QUEUE_FINISHED',final,OUT)
        lock.close()
