// Bounded research prototype; deterministic quantized pruning, original-float reranking.
// Original implementation for this attempt. No external source copied.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <vector>

using Clock=std::chrono::steady_clock;
struct Stats { uint64_t scanned, pruned, reranked, quant_ns, search_ns; };
struct Meta { double scale, qnorm2, radius; };
struct Index { const float* original; size_t n,d,pad; std::vector<uint8_t> codes; std::vector<Meta> meta; };
static thread_local const char* last_error="";
static double canonical(const float* x,const float* q,size_t d) {
    double s=0; for(size_t j=0;j<d;j++){double v=double(x[j])-double(q[j]);s+=v*v;}return s;
}
static Meta quantize(const float* x,size_t d,size_t pad,uint8_t* out,bool unsigned_code) {
    double maxabs=0;long double original_norm2=0;
    for(size_t j=0;j<d;j++) {if(!std::isfinite(x[j]))throw std::runtime_error("nonfinite");maxabs=std::max(maxabs,std::abs(double(x[j])));original_norm2+=(long double)x[j]*x[j];}
    if(original_norm2>4.0L)throw std::runtime_error("input norm above certified domain 2");
    double scale=maxabs?maxabs/127.0:1.0;int64_t sum2=0;long double err2=0;
    for(size_t j=0;j<pad;j++) {
        int c=j<d?int(std::llround(double(x[j])/scale)):0;c=std::clamp(c,-127,127);
        out[j]=unsigned_code?uint8_t(c+128):uint8_t(int8_t(c));sum2+=c*c;
        if(j<d){long double residual=(long double)x[j]-(long double)scale*c;err2+=residual*residual;}
    }
    // Outward residual padding exceeds long-double reduction/product and cast error.
    double pad_error=64.0*d*std::numeric_limits<double>::epsilon();
    double radius=std::nextafter(double(std::sqrt(err2)),std::numeric_limits<double>::infinity())+pad_error;
    return {scale,scale*scale*double(sum2),radius};
}
static int32_t int_dot(const uint8_t* x,const uint8_t* q,size_t pad,int qsum) {
    __m512i acc=_mm512_setzero_si512();
    for(size_t j=0;j<pad;j+=64) acc=_mm512_dpbusd_epi32(acc,_mm512_loadu_si512(x+j),_mm512_loadu_si512(q+j));
    return _mm512_reduce_add_epi32(acc)-128*qsum;
}
using Pair=std::pair<double,int64_t>;
extern "C" {
uint32_t scan_environment(){return _mm_getcsr();}
int scan_rounding(){return std::fegetround();}
int scan_long_double_digits(){return std::numeric_limits<long double>::digits;}
const char* scan_error(){return last_error;}
void* scan_build(const float* x,size_t n,size_t d){
    try{
        if(d==0||d>4096)throw std::runtime_error("dimension outside certified domain");
        auto p=std::make_unique<Index>(Index{x,n,d,((d+63)/64)*64,{},{}});
        p->codes.resize(n*p->pad);p->meta.resize(n);
        for(size_t i=0;i<n;i++)p->meta[i]=quantize(x+i*d,d,p->pad,p->codes.data()+i*p->pad,true);
        return p.release();
    }catch(const std::exception&){last_error="build failed: nonfinite/domain/allocation";return nullptr;}
}
void scan_free(void* handle){delete static_cast<Index*>(handle);}
size_t scan_extra_bytes(void* handle){auto&p=*static_cast<Index*>(handle);return p.codes.size()+p.meta.size()*sizeof(Meta);}
int scan_search(void* handle,const float* qs,size_t nq,size_t k,int64_t* ids,double* distances,Stats* stats){
    try{
        auto&p=*static_cast<Index*>(handle);if(!k||k>p.n)return -2;
        Stats total{};auto all_start=Clock::now();std::vector<uint8_t> qcodes(nq*p.pad);
        // For d<=4096 and input norms<=2 this exceeds the standard gamma_n
        // forward-error allowance for both canonical L2 and quantized algebra.
        const double round_pad=1024.0*p.d*std::numeric_limits<double>::epsilon();
        std::vector<Meta> qmeta(nq);std::vector<int> qsums(nq);std::vector<double> roots(nq,std::numeric_limits<double>::infinity());
        std::vector<std::priority_queue<Pair>> heaps(nq);
        for(size_t qi=0;qi<nq;qi++){
            const float*q=qs+qi*p.d;auto qt=Clock::now();qmeta[qi]=quantize(q,p.d,p.pad,qcodes.data()+qi*p.pad,false);
            int qsum=0;for(size_t j=0;j<p.pad;j++)qsum+=int8_t(qcodes[qi*p.pad+j]);qsums[qi]=qsum;
            total.quant_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-qt).count();
        }
        // One fixed cache block for every dataset and both workloads. Per-query
        // database order is unchanged, so this changes reuse, not exclusions.
        constexpr size_t block_rows=1024;
        for(size_t begin=0;begin<p.n;begin+=block_rows){
          size_t end=std::min(p.n,begin+block_rows);
          for(size_t qi=0;qi<nq;qi++){
            const float*q=qs+qi*p.d;const uint8_t*qcode=qcodes.data()+qi*p.pad;const Meta&qm=qmeta[qi];int qsum=qsums[qi];auto&heap=heaps[qi];double&root=roots[qi];
            for(size_t i=begin;i<end;i++){
                total.scanned++;const Meta&m=p.meta[i];
                if(heap.size()==k){
                    int32_t dot=int_dot(p.codes.data()+i*p.pad,qcode,p.pad,qsum);
                    double approximate=m.qnorm2+qm.qnorm2-2.0*m.scale*qm.scale*double(dot);
                    double expanded=root+m.radius+qm.radius;
                    // Strict inequality: every overlap/equality is retained.
                    if(approximate-round_pad>expanded*expanded+round_pad){total.pruned++;continue;}
                }
                total.reranked++;double dist=canonical(p.original+i*p.d,q,p.d);Pair item{dist,int64_t(i)};
                if(heap.size()<k){heap.push(item);if(heap.size()==k)root=std::sqrt(heap.top().first+round_pad);}
                else if(item<heap.top()){heap.pop();heap.push(item);root=std::sqrt(heap.top().first+round_pad);}
            }
          }
        }
        for(size_t qi=0;qi<nq;qi++){
            auto&heap=heaps[qi];for(size_t j=k;j-->0;){distances[qi*k+j]=heap.top().first;ids[qi*k+j]=heap.top().second;heap.pop();}
        }
        total.search_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-all_start).count();if(stats)*stats=total;return 0;
    }catch(const std::exception&){last_error="search failed";return -1;}
}
int scan_full(const float*x,size_t n,size_t d,const float*qs,size_t nq,size_t k,int64_t*ids,double*distances){
    for(size_t qi=0;qi<nq;qi++){
        std::priority_queue<Pair> heap;
        for(size_t i=0;i<n;i++){Pair item{canonical(x+i*d,qs+qi*d,d),int64_t(i)};if(heap.size()<k)heap.push(item);else if(item<heap.top()){heap.pop();heap.push(item);}}
        for(size_t j=k;j-->0;){distances[qi*k+j]=heap.top().first;ids[qi*k+j]=heap.top().second;heap.pop();}
    }return 0;
}
}
