#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#include <algorithm>
#include <array>
#include <chrono>
#include <thread>
#include <ctime>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#define CU(x) do { auto err=(x); if(err!=cudaSuccess){std::cerr<<#x<<": "<<cudaGetErrorString(err)<<std::endl;std::exit(2);} }while(0)
#define REQ(x) do { if(!(x)){std::cerr<<"CHECK_FAIL "<<#x<<std::endl;std::exit(3);} }while(0)
using B=__nv_bfloat16;
constexpr size_t G=4096,C=1048576,S=C+2*G,T=2*S;
static_assert(sizeof(B)==2);
__global__ void publish(B* d,const B* x,size_t n){size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;if(i<n)d[i]=x[i];}
__global__ void reduce(B* x,const B* p,size_t n){size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;if(i<n)x[i]=__float2bfloat16_rn(__bfloat162float(x[i])+__bfloat162float(p[i]));}
uint16_t seed(size_t i,int rank,int sample){uint32_t u=uint32_t(i)*2654435761u ^ (uint32_t(101+rank+7*sample)*2246822519u);return uint16_t(0x3d80u+u%1024u);}
float f32(uint16_t a){uint32_t u=uint32_t(a)<<16;float f;std::memcpy(&f,&u,4);return f;}
uint16_t rn(float f){uint32_t u;std::memcpy(&u,&f,4);return uint16_t((u+0x7fffu+((u>>16)&1u))>>16);}
int64_t ns(){timespec t{};REQ(clock_gettime(CLOCK_MONOTONIC_RAW,&t)==0);return int64_t(t.tv_sec)*1000000000+t.tv_nsec;}
int main(int argc,char**argv){
 REQ(argc==6);int rank=std::atoi(argv[1]),sock=std::atoi(argv[3]),chunks=std::atoi(argv[4]),reps=std::atoi(argv[5]);REQ(rank==0||rank==1);REQ(chunks==2||chunks==4||chunks==8);REQ(reps>0&&reps%6==0);
 int count=0,peer=0;CU(cudaGetDeviceCount(&count));REQ(count==2);CU(cudaSetDevice(rank));CU(cudaDeviceCanAccessPeer(&peer,rank,1-rank));REQ(peer==0);unsigned flags=0;CU(cudaGetDeviceFlags(&flags));REQ(flags&cudaDeviceMapHost);
 int fd=open(argv[2],O_RDWR);REQ(fd>=0);struct stat st{};REQ(fstat(fd,&st)==0&&st.st_size==T);auto h=static_cast<unsigned char*>(mmap(nullptr,T,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0));REQ(h!=MAP_FAILED);
 CU(cudaHostRegister(h,T,cudaHostRegisterPortable|cudaHostRegisterMapped));unsigned char* a=nullptr;CU(cudaHostGetDevicePointer(reinterpret_cast<void**>(&a),h,0));auto own=reinterpret_cast<B*>(a+rank*S+G);auto other=reinterpret_cast<B*>(a+(1-rank)*S+G);
 std::cout<<"REGISTER_OK "<<rank<<" "<<getpid()<<" "<<st.st_ino<<std::endl;
 uint32_t seq=0;auto barrier=[&](){uint32_t got=0;++seq;REQ(send(sock,&seq,sizeof(seq),MSG_NOSIGNAL)==sizeof(seq));REQ(recv(sock,&got,sizeof(got),0)==sizeof(got));REQ(got==seq);};
 cudaStream_t pub,red;CU(cudaStreamCreateWithFlags(&pub,cudaStreamNonBlocking));CU(cudaStreamCreateWithFlags(&red,cudaStreamNonBlocking));B* x=nullptr;CU(cudaMalloc(reinterpret_cast<void**>(&x),C));
 auto sync=[](cudaStream_t s){CU(cudaGetLastError());CU(cudaStreamSynchronize(s));};
 auto guards=[&](){for(int r=0;r<2;r++)for(size_t i=0;i<G;i++){REQ(h[r*S+i]==0xa5);REQ(h[r*S+G+C+i]==0xa5);}};
 auto run=[&](size_t bytes,int sample,int mode,bool stress){
   size_t n=bytes/2;int c=mode==0?1:chunks;REQ(n>=size_t(c));std::vector<uint16_t> in(n),out(n);for(size_t i=0;i<n;i++)in[i]=seed(i,rank,sample);
   CU(cudaMemcpyAsync(x,in.data(),bytes,cudaMemcpyHostToDevice,pub));sync(pub);
   if(stress){CU(cudaMemcpyAsync(out.data(),x,bytes,cudaMemcpyDeviceToHost,pub));sync(pub);REQ(in==out);}
   uint16_t sentinel=0x55aa;if(bytes<C){CU(cudaMemcpyAsync(x+n,&sentinel,2,cudaMemcpyHostToDevice,pub));sync(pub);std::memcpy(h+rank*S+G+bytes,&sentinel,2);}
   barrier();uint32_t before=seq;auto t0=ns();
   for(int j=0;j<c;j++){
     size_t lo=n*j/c,hi=n*(j+1)/c,len=hi-lo;unsigned blocks=(len+255)/256;
     publish<<<blocks,256,0,pub>>>(own+lo,x+lo,len);sync(pub);barrier();
     if(stress&&rank==(sample+j)%2)std::this_thread::sleep_for(std::chrono::microseconds(200));
     reduce<<<blocks,256,0,red>>>(x+lo,other+lo,len);CU(cudaGetLastError());
     if(mode!=2)sync(red);
   }
   if(mode==2)sync(red);barrier();auto t1=ns();REQ(seq-before==uint32_t(c+1));
   CU(cudaMemcpyAsync(out.data(),x,bytes,cudaMemcpyDeviceToHost,pub));sync(pub);
   for(size_t i=0;i<n;i++){auto want=rn(f32(seed(i,0,sample))+f32(seed(i,1,sample)));if(out[i]!=want){std::cerr<<"MISMATCH "<<rank<<" "<<bytes<<" "<<mode<<" "<<sample<<" "<<i<<" "<<out[i]<<" "<<want<<std::endl;REQ(out[i]==want);}}
   if(bytes<C){uint16_t got=0;CU(cudaMemcpyAsync(&got,x+n,2,cudaMemcpyDeviceToHost,pub));sync(pub);REQ(got==sentinel);std::memcpy(&got,h+rank*S+G+bytes,2);REQ(got==sentinel);}guards();
   if(stress)std::cout<<"STRESS_PASS "<<rank<<" "<<bytes<<" "<<sample<<" "<<mode<<std::endl;
   else if(sample>=0)std::cout<<"SAMPLE "<<rank<<","<<bytes<<","<<sample<<","<<mode<<","<<t0<<","<<t1<<","<<c+1<<std::endl;
 };
 for(size_t bytes:{34u,8194u,1048574u,1048576u})for(int j=0;j<4;j++)for(int mode=0;mode<3;mode++)run(bytes,j,mode,true);
 const int orders[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
 for(size_t bytes:{8192u,32768u,262144u,1048576u}){for(int i=-6;i<reps;i++)for(int mode:orders[(i+6)%6])run(bytes,i,mode,false);std::cout<<"CASE_PASS "<<rank<<" "<<bytes<<std::endl;}
 barrier();CU(cudaFree(x));CU(cudaStreamDestroy(pub));CU(cudaStreamDestroy(red));CU(cudaHostUnregister(h));REQ(munmap(h,T)==0);REQ(close(fd)==0);REQ(close(sock)==0);std::cout<<"DONE "<<rank<<" "<<seq<<std::endl;
}
