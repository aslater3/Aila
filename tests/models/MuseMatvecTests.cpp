#include "models/MuseMatvec.hpp"
#include <iostream>
#include <random>
int main(){
    sycl::queue q(sycl::gpu_selector_v,sycl::property::queue::in_order{});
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