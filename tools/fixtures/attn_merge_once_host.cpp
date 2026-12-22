// CPU simulation of the normalizer and first ungated output of the actual CUDA attn_merge.
// Weight/denominator arithmetic uses the host math library, not the GPU libdevice.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <coroutine>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
using std::size_t;
static constexpr int WIDTH=256;
static constexpr uint32_t CANARY=0x5f912034U;
static void check(bool b,const char* m){if(!b)throw std::runtime_error(m);}
static uint32_t bits(float v){return std::bit_cast<uint32_t>(v);}
static float fp(uint32_t v){return std::bit_cast<float>(v);}
struct Dims{int x,y,z;};
static Dims blockIdx{},gridDim{},threadIdx{},blockDim{WIDTH,1,1};
struct Counts{uint64_t mx=0,ex=0,maxread=0,sumread=0,valueread=0;int barriers=0;};
static Counts ct{};
struct Parts{
 const float* p;int hd;
 float operator[](size_t at)const{
    size_t i=at%(hd+2);
    if(i==(unsigned)hd)++ct.maxread;else if(i==(unsigned)hd+1)++ct.sumread;else ++ct.valueread;
    return p[at];
 }
};
static std::array<uint32_t,256> observed_l,observed_w;
static float counted_max(float a,float b){++ct.mx;return std::fmax(a,b);}
static float counted_exp(float x){++ct.ex;return std::exp(x);}
struct Lane{
 struct promise_type{
    int site=-1;
    Lane get_return_object(){return Lane{std::coroutine_handle<promise_type>::from_promise(*this)};}
    std::suspend_always initial_suspend() noexcept{return {};} std::suspend_always final_suspend() noexcept{return {};}
    void return_void() noexcept{} void unhandled_exception(){std::terminate();}
 };
 using Handle=std::coroutine_handle<promise_type>;Handle h{};
 explicit Lane(Handle v):h(v){} Lane(Lane&& a) noexcept:h(std::exchange(a.h,{})){} Lane(const Lane&)=delete;
 ~Lane(){if(h)h.destroy();}
};
struct Fence{
 int site;bool await_ready() const noexcept{return false;}
 void await_suspend(Lane::Handle h){h.promise().site=site;}void await_resume()const noexcept{}
};
#define __shared__ static
#define __syncthreads() co_await Fence{__LINE__}
#define fmaxf counted_max
#define expf counted_exp
#include "merge_bodies.inc"
#undef expf
#undef fmaxf
#undef __syncthreads
#undef __shared__
using Kernel=Lane (*)(const float*,const float*,float*,int,int,const int*,int,int,signed char*,const float*);
struct Result {std::vector<uint32_t> out;std::array<uint32_t,WIDTH> den,weight;Counts c;};
static Result run(Kernel f,const std::vector<float>& part,int hd,int ns,int ns1,int nhead,int z,int h,const int* step,int threshold,const float* sink,unsigned seed){
 gridDim={nhead,1,3};blockIdx={h,0,z};
 observed_w.fill(CANARY);observed_l.fill(CANARY);ct={};
 std::vector<float> out(3*nhead*hd,fp(CANARY)),gate(3*nhead*2*hd,fp(CANARY));
 std::vector<Lane> lanes;lanes.reserve(WIDTH);
 for(int i=0;i<WIDTH;++i)lanes.emplace_back(f(part.data(),gate.data(),out.data(),hd,ns,step,ns1,threshold,nullptr,sink));
 bool done=false;
 for(int k=0;k<8 && !done;++k){
    int site=-1,joined=0;
    for(int i=0;i<WIDTH;++i){
        int j=(i*173+int(seed%251)+k*37)&255;threadIdx.x=j;
        auto x=lanes[j].h;check(!x.done(),"lane resumed after completion");x.resume();
        if(x.done()){++joined;continue;}
        if(site<0)site=x.promise().site;
        check(site==x.promise().site,"nonuniform CTA synchronization");
    }
    if(joined){check(joined==WIDTH,"partial CTA return");done=true;}else ++ct.barriers;
 }
 check(done,"barrier bound");std::vector<uint32_t> outbits;for(float v:out)outbits.push_back(bits(v));
 return {std::move(outbits),observed_l,observed_w,ct};
}
static uint64_t cases=0,active32=0;
static uint64_t host_den_old=0,host_den_new=0;
static void sample(int hd,int ns,int ns1,bool alt,int mode,bool with_sink,int z,int h,unsigned seed){
 int nhead=3,live=alt?ns1:ns,step[6]={199999,11,24500,13,515001,16};
 int threshold=alt?step[2*z]+2:step[2*z]+1;
 size_t perRow=nhead*ns*(hd+2),base=z*perRow+h*live*(hd+2);
 std::vector<float> part(3*perRow,fp(0x7fc08ade)),sink={-.71f,.81f,1.3f};
 int pick=int(seed%unsigned(std::max(1,live)));
 for(int s=0;s<live;++s){
    size_t a=base+size_t(s)*(hd+2);
    for(int d=0;d<hd;++d){int iv=(s*47+d*7+int(seed%89))%213-106;part[a+d]=((d&1)?-1:1)*iv*.0091f;}
    float m=float((s*67+23+seed)%101)-50.2f, l=float(1+(s*13)%17)/9.31f;
    switch(mode){
        case 0: break;
        case 1: m=0.0f;l=1.0f+float(s&7)*.001f;break;
        case 2: m=(s==pick)?3.1f:-INFINITY;l=s==pick?0.31f:0.0f;break;
        case 3: m=(s&1)?90.1f:-98.5f;l= s%3? .00001f : 400000.25f; break;
        case 4: m=0.0f;l= s==0?16777216.0f:1.0f;break; // FP32 addition order matters.
        case 5: m=(s&1)?+0.0f:-0.0f;l=(s==pick)?fp(0x000000b1U):0.f;break;
        case 6: m=-INFINITY;l=0.0f;break; // malformed all-empty data; compare produced bits, not a valid head.
        case 7: m=(s==pick)?fp(0x7fc53412U):m;l=s==pick?0.0f:l;break;
    }
    if(mode==2 && s!=pick)for(int d=0; d<hd;++d)part[a+d]=0; // canonical empty split
    part[a+hd]=m;part[a+hd+1]=l;
 }
 const float* sk=with_sink?sink.data():nullptr;
 auto r=[&](Kernel k,unsigned shift){return run(k,part,hd,ns,ns1,nhead,z,h,step,threshold,sk,seed+shift);};
 auto old=r(original,0);auto off=r(disabled,5);auto on=r(enabled,17);auto hip=r(hipoff,92);
 for(const auto* v:{&off,&on,&hip})check(old.out==v->out && old.den==v->den && old.weight==v->weight,"normalized outputs, broadcast or weights differ");
 for(const auto* v:{&old,&off,&hip}){
    check(v->c.barriers==3 && v->c.mx==uint64_t(WIDTH)*(live+with_sink) && v->c.sumread==uint64_t(WIDTH)*live &&
          v->c.ex==unsigned(live)+unsigned(with_sink)*WIDTH,"baseline source counter mismatch");
 }
 check(on.c.barriers==4 && on.c.mx==unsigned(live+with_sink) && on.c.sumread==unsigned(live) && on.c.ex==unsigned(live+with_sink),"opt-in source counter mismatch");
 check(old.c.maxread==unsigned(live) && on.c.maxread==old.c.maxread && old.c.valueread==uint64_t(hd)*live && on.c.valueread==old.c.valueread,"partial value load changed");
 for(int i=1;i<WIDTH;++i)check(old.den[i]==old.den[0],"head denominator was not uniform");
 for(int i=live;i<WIDTH;++i)check(old.weight[i]==CANARY,"weight outside active range");
 for(size_t i=0;i<old.out.size();++i)if(i<size_t((z*nhead+h)*hd)||i>=size_t((z*nhead+h+1)*hd))check(old.out[i]==CANARY,"different head modified");
 if(mode<=5){
   // Independent ordered reference for max and weights. Den and weighted outputs are checked by actual duplicate body A/B above.
   float m=-INFINITY;for(int s=0;s<live;++s)m=std::fmax(m,part[base+s*(hd+2)+hd]);if(with_sink)m=std::fmax(m,sink[h]);
   for(int s=0;s<live;++s)check(old.weight[s]==bits(std::exp(part[base+s*(hd+2)+hd]-m)),"weight order/oracle mismatch");
 }
 ++cases;if(live==32)++active32;host_den_old+=old.c.sumread;host_den_new+=on.c.sumread;
}
int main() try {
 unsigned seed=1;
 for(int hd : {64,128,256,512}) for(int ns : {16,32}) for(bool alt : {false,true}) for(int mode=0; mode<8; ++mode) for(bool sk:{false,true}){
    int ns1=ns==16?4:16;int z=int(seed%3),h=int((seed/3)%3);sample(hd,ns,ns1,alt,mode,sk,z,h,seed++);
 }
 for(int n:{1,2,7,31,33,63,127,255,256})for(int mode:{0,2,4})sample(64,n,1,false,mode,mode!=2,2,1,seed++);
 check(cases==283 && active32==64,"fixture count");
 std::cout<<"CTA cases="<<cases<<" active_32_split_cases="<<active32<<" logical_scalar_sum_reads="<<host_den_old<<" -> "<<host_den_new<<" original_barriers=3 candidate_barriers=4 device_runs=0\n";
 return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
