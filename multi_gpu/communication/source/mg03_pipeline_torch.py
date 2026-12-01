import datetime,os,socket,sys,time
from pathlib import Path
import torch
import torch.distributed as dist
rank=int(sys.argv[1]); out=Path(sys.argv[2]); sock=socket.socket(fileno=int(sys.argv[3])); chunks=int(sys.argv[4]); reps=int(sys.argv[5]); kind=sys.argv[6]
assert chunks in (2,4) and reps%6==0 and kind in ('linear','mlp')
assert torch.cuda.device_count()==2 and torch.cuda.nccl.version()==(2,29,7)
torch.cuda.set_device(rank);torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
raw=lambda:time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
seq=0
def barrier():
    global seq
    seq+=1; v=seq.to_bytes(8,'little');sock.sendall(v);assert sock.recv(8)==v

def gen(shape,s):
    g=torch.Generator().manual_seed(s)
    return (torch.randint(-2,3,shape,generator=g,dtype=torch.int32).float()/16).to(device='cuda',dtype=torch.bfloat16)

def operands(m,r):
    if kind=='linear':return gen((m,1024),1000+r),gen((1024,1024),2000+r),None
    return gen((m,1024),1000),gen((1024,1024),2000+r),gen((1024,1024),3000+r)

def reference(m,r):
    a,w,v=operands(m,r)
    if kind=='linear':return (a.float()@w.float()).to(torch.bfloat16)
    return (torch.nn.functional.silu(a@w)@v)

print('INIT',rank,os.getpid(),flush=True)
dist.init_process_group('nccl',init_method=(out/'store').as_uri(),rank=rank,world_size=2,timeout=datetime.timedelta(seconds=30))
try:
    comp=torch.cuda.Stream();comm=torch.cuda.Stream()
    ready=[torch.cuda.Event() for _ in range(chunks)];done=[torch.cuda.Event() for _ in range(chunks)]
    orders=((0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0))
    for m in (16,128,512,2048):
        a,w,v=operands(m,rank);y=torch.empty((m,1024),device='cuda',dtype=torch.bfloat16)
        hidden=torch.empty_like(y) if kind=='mlp' else None
        ref=(reference(m,0).float()+reference(m,1).float()).to(torch.bfloat16)
        torch.cuda.synchronize()
        for i in range(-6,reps):
            for mode in orders[(i+6)%6]:
                c=1 if mode==0 else chunks
                barrier();t0=raw()
                for j in range(c):
                    lo=m*j//c;hi=m*(j+1)//c
                    with torch.cuda.stream(comp):
                        if mode==1 and j:comp.wait_event(done[j-1])
                        if kind=='linear':torch.mm(a[lo:hi],w,out=y[lo:hi])
                        else:
                            torch.mm(a[lo:hi],w,out=hidden[lo:hi]); torch.nn.functional.silu(hidden[lo:hi],inplace=True)
                            torch.mm(hidden[lo:hi],v,out=y[lo:hi])
                        ready[j].record(comp)
                    with torch.cuda.stream(comm):
                        comm.wait_event(ready[j]);work=dist.all_reduce(y[lo:hi],async_op=True);work.wait();done[j].record(comm)
                comm.synchronize();t1=raw()
                if kind=='linear':assert torch.equal(y,ref),('LINEAR_MISMATCH',rank,m,mode,float((y.float()-ref.float()).abs().max()))
                else:torch.testing.assert_close(y,ref,rtol=0.01,atol=0.005)
                if i==0:print('REFERENCE_PASS',rank,m,mode,'max_abs',float((y.float()-ref.float()).abs().max()),flush=True)
                if i>=0:print(f'SAMPLE {rank},{m},{i},{mode},{t0},{t1},{c}',flush=True)
        print('CASE_PASS',rank,m,flush=True)
    lib=Path.home()/'llm/.venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2'
    paths={Path(l.split(maxsplit=5)[-1].strip()).resolve() for l in Path('/proc/self/maps').read_text().splitlines() if '/libnccl.so' in l}
    assert paths=={lib.resolve()},paths
    print('NCCL_MAP_PASS',rank,str(lib),flush=True)
    barrier()
finally:
    dist.destroy_process_group();sock.close()
print('DONE',rank,seq,flush=True)
