// Focused failed-construction ownership check. SPDX-License-Identifier: MIT
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
static std::atomic<long> live_allocations{0};
static long until_failure=-1;
void* operator new(std::size_t n) {
    if(until_failure==0){until_failure=-1;throw std::bad_alloc();}
    if(until_failure>0)--until_failure;
    void*p=std::malloc(n?n:1);if(!p)throw std::bad_alloc();++live_allocations;return p;
}
void operator delete(void*p) noexcept {if(p){--live_allocations;std::free(p);}}
void operator delete(void*p,std::size_t) noexcept {::operator delete(p);}
void* operator new[](std::size_t n){return ::operator new(n);}
void operator delete[](void*p) noexcept {::operator delete(p);}
void operator delete[](void*p,std::size_t) noexcept {::operator delete(p);}
#include "../exact_scan.cpp"
int main(){
    float x[128]{};
    auto verify=[&](){long before=live_allocations.load();void*h=scan_build(x,2,64);
        if(h){scan_free(h);return false;}return live_allocations.load()==before;};
    x[64]=3.0f;if(!verify())return 1;
    x[64]=std::numeric_limits<float>::quiet_NaN();if(!verify())return 2;
    x[64]=0;
    for(long fail=0;fail<3;fail++){until_failure=fail;if(!verify())return 3+int(fail);until_failure=-1;}
    std::puts("Failed domain/nonfinite builds and 3 allocation-failure stages release all tracked allocations.");
    return 0;
}
