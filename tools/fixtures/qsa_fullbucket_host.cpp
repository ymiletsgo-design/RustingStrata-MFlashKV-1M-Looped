// CPU-only SIMT contract adapter for the extracted qsa_select bodies; no CUDA runtime or timing.
#include <algorithm>
#include <array>
#include <coroutine>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>
using std::min; using std::size_t;
static void check(bool b, const char* message) { if (!b) throw std::runtime_error(message); }
static constexpr int WIDTH=1024, sentinel=-9822;
struct Dim { int x; };
static Dim threadIdx,blockIdx,blockDim{WIDTH};
static uint64_t visits[4];
static int atomicAdd(int* p,int d){int prev=*p;*p+=d;return prev;}
static unsigned atomicOr(unsigned* p,unsigned d){unsigned prev=*p;*p|=d;return prev;}
struct Lane {
    struct promise_type {
        int kind=0,site=0,v=0,exclusive=0; int* total=nullptr;
        Lane get_return_object(){return Lane{std::coroutine_handle<promise_type>::from_promise(*this)};}
        std::suspend_always initial_suspend() noexcept {return {};}
        std::suspend_always final_suspend() noexcept {return {};}
        void return_void() noexcept {}
        void unhandled_exception(){std::terminate();}
    };
    using Handle=std::coroutine_handle<promise_type>;
    Handle h{};
    explicit Lane(Handle v):h(v){}
    Lane(Lane&& a) noexcept:h(std::exchange(a.h,{})){}
    Lane(const Lane&)=delete;
    ~Lane(){if(h)h.destroy();}
};
struct Fence {
    int site;
    bool await_ready() const noexcept {return false;}
    void await_suspend(Lane::Handle h){h.promise().site=site;h.promise().kind=1;}
    void await_resume() const noexcept {}
};
struct Scan {
    int site,v; int* out; Lane::promise_type* state=nullptr;
    bool await_ready() const noexcept {return false;}
    void await_suspend(Lane::Handle h){state=&h.promise();state->site=site;state->kind=2;state->v=v;state->total=out;}
    int await_resume() const noexcept {return state->exclusive;}
};
#define __shared__ static
#define __syncthreads() co_await Fence{__LINE__}
#define block_scan(v,p) co_await Scan{__LINE__,v,p}
#include "qsa_bodies.inc"
#undef block_scan
#undef __syncthreads
#undef __shared__
using Kernel=Lane (*)(const float*,int*,unsigned*,const int*,int,int,int,int,int);
struct Result {std::vector<int> s;std::vector<unsigned> m;uint64_t keys;};
static Result execute(Kernel f,const std::vector<unsigned>& scores,int pos,int row,int top,bool mask,bool permute) {
    // All buffers span the same strided rows including invalid tail and untouched guard words.
    int nbs=scores.size(), sst=4*top+8, mw=mask?(nbs+32)/32:0;
    std::vector<unsigned> pool(size_t(row+2)*nbs,0xdeadbeefU);
    std::copy(scores.begin(),scores.end(),pool.begin()+row*nbs);
    Result o{std::vector<int>(size_t(row+2)*sst,sentinel),std::vector<unsigned>(size_t(row+2)*std::max(mw,1),0xa5a5a5a5U),0};
    std::fill(std::begin(visits),std::end(visits),0);
    blockIdx={row}; int r0=3, step[1]={pos-row-r0};
    std::vector<Lane> lanes; lanes.reserve(WIDTH);
    for(int t=0;t<WIDTH;++t) lanes.emplace_back(f(reinterpret_cast<const float*>(pool.data()),o.s.data(),o.m.data(),step,r0,nbs,top,sst,mw));
    bool completed=false;
    for(int epoch=0;epoch<96 && !completed;++epoch) {
        int done=0,site=-1,kind=-1;
        for(int i=0;i<WIDTH;++i) {
            int t=permute ? ((i*683+epoch*19)&1023):i; threadIdx.x=t;
            auto h=lanes[t].h; check(!h.done(),"lane joined twice");h.resume();
            if(h.done()){++done;continue;}
            if(site==-1){site=h.promise().site;kind=h.promise().kind;}
            check(site==h.promise().site && kind==h.promise().kind,"nonuniform collective program counter");
        }
        if(done){check(done==WIDTH,"partial CTA return");completed=true;continue;}
        if(kind==2) {
            int total=0;
            for(auto& l:lanes){auto& p=l.h.promise();p.exclusive=total;total+=p.v;}
            for(auto& l:lanes)*l.h.promise().total=total;
        } else check(kind==1,"missing block collective");
    }
    check(completed,"barrier bound");o.keys=std::accumulate(std::begin(visits),std::end(visits),uint64_t{0});return o;
}
struct Totals {uint64_t cases=0, dense=0, shortened=0, unchanged=0, minpos=0, maxcut=0, million=0, million_cut=0; std::array<uint64_t,5> passes{};} totals;
static std::mt19937 rng(944931);
static void one(const std::vector<unsigned>& bits,int nb,int tail,int top,int row,bool mask) {
#ifdef MASK_ONLY_NEGATIVE
    if(!mask)return;  // A deliberately wrong rank cannot escape a fixed-width bitmap in mutation controls.
#endif
    check(nb>=0 && nb<=(int)bits.size() && tail>=0 && tail<4 && 4*nb+tail>0,"invalid fixture");
    int pos=4*nb+tail-1;int sst=4*top+8, mw=mask?(int(bits.size())+32)/32:0;
    auto a=execute(oldkernel,bits,pos,row,top,mask,false);
    auto b=execute(offkernel,bits,pos,row,top,mask,true);
    auto c=execute(onkernel,bits,pos,row,top,mask,true);
    auto hip=execute(hipkernel,bits,pos,row,top,mask,false);
    check(a.s==b.s && b.s==c.s && b.s==hip.s && a.m==b.m && b.m==c.m && b.m==hip.m,"A/B ordered output mismatch");
    check(a.keys==b.keys && a.keys==hip.keys,"changed disabled/HIP inspect count");
    std::vector<int> sel(a.s.size(),sentinel);
    std::vector<unsigned> m(a.m.size(),0xa5a5a5a5U);
    if(nb<=top){
        ++totals.dense;
        if(mask) std::fill(m.begin()+row*mw,m.begin()+(row+1)*mw,~0u);else sel[row*sst]=-1;
        check(a.keys==0 && c.keys==0,"dense row scored");
    }else{
        check(a.keys==4ull*nb && c.keys%nb==0 && c.keys>=unsigned(nb) && c.keys<=a.keys,"radix visit bound");
        int passes=int(c.keys/nb);++totals.passes[passes];
        if(a.keys>c.keys)++totals.shortened;else ++totals.unchanged;
        if(nb>=250000){++totals.million;if(a.keys>c.keys)++totals.million_cut;}
        if(mask)std::fill(m.begin()+row*mw,m.begin()+(row+1)*mw,0);
        std::vector<int> order(nb);std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int i,int j){return bits[i]>bits[j] || (bits[i]==bits[j] && i<j);});
        order.resize(top);std::sort(order.begin(),order.end());int n=0;
        for(int i:order) {
            if(mask)m[row*mw+(i>>5)]|=1u<<(i&31);
            else for(int j=0;j<4;++j)sel[row*sst+1+n++]=4*i+j;
        }
        if(mask)m[row*mw+(nb>>5)]|=1u<<(nb&31);
        else{for(int j=0;j<tail;++j)sel[row*sst+1+n++]=4*nb+j;sel[row*sst]=n;}
    }
    check(a.s==sel && a.m==m,"stable order/tie/tail/guards differ from independent sort");++totals.cases;
}
static std::vector<unsigned> make(int n,int mode) {
    std::vector<unsigned> s(n+7,0x417fffffU);
    for(int i=0;i<n;++i)s[i]=
        mode==0 ? 0u : mode==1 ? (i%2? 0x3f1234ffu:0x3f123400u) : mode==2 ? 0x3f000000u+(rng()%65536) :
        mode==3 ? (i%7==0?0x41000000u:0x3e000000u+(rng()%0xefffff)) :
        mode==4 ? 0x3f000000u+unsigned(i) : mode==5 ? unsigned(rng()%0x7f800001u) :
        mode==6 ? 0x3f010000u+((i%8)<<12)+(i%3?0u:2u) : (i%9==0?0x7f800000u:unsigned(i%251));
    return s;
}
int main() try {
    static_assert(sizeof(unsigned)==4 && sizeof(float)==4);
    for(int n:{0,1,2,3,7,31,32,33,255,256,257,1023,1024,1025,4097}){
        for(int mode=0;mode<8;++mode){auto scores=make(n,mode);
            std::set<int> ranks={0,1,std::max(0,n-1),n,n+1,n/3};
            for(int top:ranks) for(int shape=0;shape<2;++shape){
                int tail=(top+shape+mode)%4;if(4*n+tail==0)tail=1;
                one(scores,n,tail,top,1+(top%2),shape);
            }
        }
    }
    // Values exactly on the chosen prefix floor, above it in the same complete bin,
    // a greater bin, and immediately below with all suffix bits set; permute the original block order.
    std::vector<unsigned> border={0x3fffffffu,0x40000000u,0x3fffffffu,0x41000000u,0x40ffffffu,0x40000000u,0x3f1234ffu,0x40000023u};
    for(int i=0;i<8;++i){std::rotate(border.begin(),border.begin()+1,border.end());for(int top:{2,4,5,6})for(bool mask:{false,true})one(border,8,i%4,top,i%3,mask);}
    for(int n:{250000,262144})for(int mode:{0,2,3,4,5,6})for(bool mask:{false,true}){
        auto s=make(n,mode);one(s,n,mask?3:0,mode==3?(n+6)/7:512,1,mask);
    }
    check(totals.shortened && totals.unchanged && totals.passes[1] && totals.passes[2] && totals.passes[3] && totals.passes[4],"no coverage of each possible exit");
    check(totals.million_cut && totals.million>totals.million_cut,"no mixed long-context coverage");
    std::cout<<"functional row cases="<<totals.cases<<" dense="<<totals.dense<<" sparse_by_radix_passes[1..4]="<<totals.passes[1]<<","<<totals.passes[2]<<","<<totals.passes[3]<<","<<totals.passes[4]<<" million_position_cases="<<totals.million<<" shortened_million="<<totals.million_cut<<" CUDA_device_runs=0\n";
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
