#include "models/MuseMatvec.hpp"
#include "models/MuseNativePP.hpp"
#include <iostream>
#include <random>
int main(){
 sycl::queue q{sycl::gpu_selector_v,sycl::property::queue::in_order{}};
 std::mt19937 rng(42);
 for(int k:{4096,6656,19968}){
  constexpr int n=2048;
  auto w=sycl::malloc_shared<muse::Block>(n*k/64,q);
  auto x=sycl::malloc_shared<float>(32*k,q), y=sycl::malloc_shared<float>(32*n,q), ref=sycl::malloc_shared<float>(32*n,q);
  if(!w||!x||!y||!ref)return 2;
  for(int i=0;i<n*k/64;i++){for(auto& c:w[i].codes)c=rng();w[i].scale=(1+rng()%5)*.001f;w[i].bias=-7.5f*float(w[i].scale);}
  {
   muse::NativePP pp;pp.init(q);
   for(int pass=0;pass<2;pass++){
    for(int i=0;i<32*k;i++)x[i]=float(int(rng()%2001)-1000)*.001f;
    for(int i=0;i<32;i+=8)muse::project<8>(q,w,x+i*k,ref+i*n,n,k);
    pp.run(q,{{w,x,y,n,k}});
    double err=0,sum=0;
    for(int i=0;i<32*n;i++){double d=y[i]-ref[i];err+=d*d;sum+=double(ref[i])*ref[i];}
    double rel=std::sqrt(err/sum);std::cout<<k<<" replay="<<pass<<" rel="<<rel<<std::endl;
    if(!(rel<.002))return 3;
    if(pass){
     auto start=std::chrono::steady_clock::now();
     for(int rep=0;rep<5;rep++)pp.run(q,{{w,x,y,n,k}});
     std::cout<<"kernel ms "<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/5<<std::endl;
    }
   }
  }
  sycl::free(w,q);sycl::free(x,q);sycl::free(y,q);sycl::free(ref,q);
 }
}