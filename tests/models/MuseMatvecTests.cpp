#include "models/MuseMatvec.hpp"
#include <iostream>
#include <random>
// Time device work only. Rotate through three different device allocations.
static void bench(sycl::queue& q,int rows,int cols){
    size_t n=size_t(rows)*cols/64;
    auto w=sycl::malloc_device<muse::Block>(3*n,q);
    auto x=sycl::malloc_device<float>(cols,q),y=sycl::malloc_device<float>(rows,q);
    if(!w||!x||!y)throw std::bad_alloc();
    q.memset(w,0x28,3*n*sizeof(muse::Block));q.fill(x,.01f,cols);
    double time[2]={};
    for(int i=0;i<13;i++)for(int j=0;j<2;j++){
        int which=(j+i)%2;
        auto weights=w+(i%3)*n;
        auto ev=which?muse::project_pair(q,weights,x,y,rows,cols):muse::project(q,weights,x,y,rows,cols);
        ev.wait_and_throw();
        if(i)time[which]+=ev.get_profiling_info<sycl::info::event_profiling::command_end>()-
                         ev.get_profiling_info<sycl::info::event_profiling::command_start>();
    }
    for(int i=0;i<2;++i)std::cout<<rows<<"x"<<cols<<" paired="<<i<<" us="<<time[i]/12000
        <<" effective GB/s="<<n*sizeof(muse::Block)*12/time[i]<<std::endl;
    sycl::free(w,q);sycl::free(x,q);sycl::free(y,q);
}
int main(){
    sycl::queue q(sycl::gpu_selector_v,sycl::property_list{sycl::property::queue::in_order{},sycl::property::queue::enable_profiling{}});
    if(std::getenv("AILA_MUSE_MATVEC_BENCH")){bench(q,19968,6656);bench(q,6656,19968);bench(q,6656,4096);}
    std::mt19937 gen(17);
    std::uniform_real_distribution<float> rnd(-1,1);
    for(int n:{4096,6656,19968}){
        constexpr int rows=256;
        auto w=sycl::malloc_shared<muse::Block>(rows*n/64,q);
        auto x=sycl::malloc_shared<float>(8*n,q);auto y=sycl::malloc_shared<float>(8*rows,q);
        for(int i=0;i<8*n;i++)x[i]=rnd(gen);
        for(int i=0;i<rows*n/64;i++){
            for(auto& c:w[i].codes)c=gen()&255;
            w[i].scale=.01f+.005f*rnd(gen);w[i].bias=-.075f+.01f*rnd(gen);
        }
        muse::project(q,w,x,y,rows,n);q.wait_and_throw();double worst=0;
        auto single=std::vector<float>(y,y+rows);
        muse::project_pair(q,w,x,y,rows,n).wait_and_throw();
        for(int i=0;i<rows;i++)if(!(std::abs(single[i]-y[i])<.0002f))return 4;
        muse::project<8>(q,w,x,y,rows,n);q.wait_and_throw();
        for(int t=0;t<8;t++)for(int i=0;i<rows;i++){
            double ref=0;
            for(int k=0;k<n;k++){
                auto& b=w[(i*n+k)/64];int code=(b.codes[k%32]>>(k%64>=32?4:0))&15;
                ref+=x[t*n+k]*(double(float(b.scale))*code+float(b.bias));
            }
            if(!std::isfinite(y[t*rows+i])||!std::isfinite(single[i])||(t==0 && std::abs(single[i]-ref)>0.0002))return 2;
            worst=std::max(worst,std::abs(ref-y[t*rows+i]));
        }
        std::cout<<n<<" max abs "<<worst<<'\n';if(worst>0.0002)return 1;
        if(n==6656){
            auto others=sycl::malloc_shared<float>(3*8*rows,q);
            auto wt=sycl::malloc_shared<muse::Block>(rows*n/64,q);
            for(int j=0;j<rows*n/64;j++){wt[j]=w[j];wt[j].scale=-w[j].scale;wt[j].bias=-w[j].bias;}
            muse::project<8,true>(q,w,x,y,rows,n,wt,w,wt,others,others+8*rows,others+16*rows);
            q.wait_and_throw();
            for(int j=0;j<8*rows;j++){
                if(!std::isfinite(y[j]) || !(std::abs(others[j]+y[j])<.0002) || !(std::abs(others[j+8*rows]-y[j])<.0002) || !(std::abs(others[j+16*rows]+y[j])<.0002))return 3;
            }
            sycl::free(others,q);sycl::free(wt,q);std::cout<<"QKVG PASS\n";
        }
        sycl::free(w,q);sycl::free(x,q);sycl::free(y,q);
    }
}