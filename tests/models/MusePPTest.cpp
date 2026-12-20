#include "models/MuseMatvec.hpp"
#include "models/MuseNativePP.hpp"
#include <iostream>
#include <random>
namespace muse {
struct NativeGraphChecks {
    static void execute(NativePP& pp){
        pp.check(zeCommandListClose(pp.tile));
        pp.check(zeCommandQueueExecuteCommandLists(pp.cq,1,&pp.tile,nullptr));
        pp.check(zeCommandQueueSynchronize(pp.cq,UINT64_MAX));
        pp.check(zeCommandListReset(pp.tile));
    }
    static void run(sycl::queue& q){
        NativePP pp;pp.init(q);
        ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};desc.commandQueueGroupOrdinal=pp.ordinal;
        pp.check(zeCommandListCreate(pp.ctx,pp.dev,&desc,&pp.tile));pp.graphs[0]=pp.tile;
        constexpr int n=256,k=6656,blocks=k/64;
        auto w=sycl::malloc_shared<Block>(n*blocks,q),stripe=sycl::malloc_shared<Block>(n*blocks,q);
        auto x=sycl::malloc_shared<float>(128*k,q),y=sycl::malloc_shared<float>(128*n,q),ref=sycl::malloc_shared<float>(128*n,q);
        if(!w||!stripe||!x||!y||!ref)throw std::bad_alloc();
        std::mt19937 gen(19);
        for(int i=0;i<128*k;i++)x[i]=(int(gen()%2001)-1000)*.001f;
        for(int i=0;i<n;i++)for(int j=0;j<blocks;j++){
            Block& b=w[i*blocks+j];for(auto& c:b.codes)c=gen();
            b.scale=(1+gen()%5)*.001f;b.bias=-7.5f*float(b.scale);
            stripe[(i/8*blocks+j)*8+i%8]=b;
        }
        for(int i=0;i<128;i+=8)project<8>(q,w,x+i*k,ref+i*n,n,k);
        q.wait_and_throw();
        // Independent one-row outputs for every verifier row, not just row 0.
        std::vector<float> serial(16*n);
        for(int r=0;r<16;r++){
            pp.launch("glimmer_mv1",128,n/8,stripe,x+r*k,y,n,k);
            execute(pp);std::copy_n(y,n,serial.data()+r*n);
        }
        for(int batch:{1,2,4,8,16,32,64,128}){
            if(batch<32){
                auto name="glimmer_mv"+std::to_string(batch);
                pp.launch(name.c_str(),128,n/8,stripe,x,y,n,k);
            }else{
                pp.launch("glimmer_pack",128,batch*k/128,x,pp.packed,k);pp.barrier();
                pp.launch("glimmer_strip",32,n/8*(batch/32),stripe,pp.packed,y,n,k,batch/32);
            }
            execute(pp);
            if(batch<=16 && !std::equal(y,y+batch*n,serial.data()))
                throw std::runtime_error("verifier row differs from serial projection");
            double e=0,d=0;
            for(int i=0;i<batch*n;i++){double diff=y[i]-ref[i];e+=diff*diff;d+=double(ref[i])*ref[i];}
            std::cout<<"strip rows="<<batch<<" rel="<<std::sqrt(e/d)<<std::endl;
            if(!(std::sqrt(e/d)<(batch<32?.00001:.002)))throw std::runtime_error("strip mismatch");
        }
        sycl::free(x,q);sycl::free(y,q);sycl::free(ref,q);sycl::free(w,q);sycl::free(stripe,q);
        auto logits=sycl::malloc_shared<float>(2*202048,q);auto tmp=sycl::malloc_shared<int>(2*790,q);
        auto result=sycl::malloc_shared<int>(2,q);
        if(!logits||!tmp||!result)throw std::bad_alloc();
        for(unsigned bits:{0x7fc00000u,0x7f800000u,0xff800000u}){
            std::fill_n(logits,2*202048,-1.f);logits[202047]=logits[511]=3.f;
            logits[202048+1000]=sycl::bit_cast<float>(bits);
            pp.launch("glimmer_top",256,1580,logits,tmp,result,0);pp.barrier();
            pp.launch("glimmer_top",256,2,logits,tmp,result,1);execute(pp);
            if(result[0]!=511 || result[1]!=-1)throw std::runtime_error("bad graph argmax");
        }
        sycl::free(logits,q);sycl::free(tmp,q);sycl::free(result,q);
        std::cout<<"native selection PASS"<<std::endl;
        constexpr int capacity=2048+128,D=4096,B=128;
        auto query=sycl::malloc_shared<float>(D*B,q),gate=sycl::malloc_shared<float>(D*B,q);
        auto base=sycl::malloc_shared<float>(D*B,q),group=sycl::malloc_shared<float>(D*B,q);
        auto kc=sycl::malloc_shared<sycl::half>(capacity*256,q),vc=sycl::malloc_shared<sycl::half>(capacity*256,q);
        auto ctrl=sycl::malloc_shared<int>(2,q);
        if(!query||!gate||!base||!group||!kc||!vc||!ctrl)throw std::bad_alloc();
        for(int i=0;i<D*B;i++){query[i]=std::sin(i*.021f);gate[i]=std::cos(i*.017f);}
        for(int i=0;i<capacity*256;i++){kc[i]=std::sin(i*.013f);vc[i]=std::cos(i*.007f);}
        for(int pos:{0,2047,2048,2049,2175,4351}){
            ctrl[0]=pos;ctrl[1]=pos==0?127:9;
            int ring=pos?capacity:0;
            pp.launch("muse_att",128,B*32,query,kc,vc,gate,base,ctrl,ring);
            pp.launch("glimmer_att4",128,B*8,query,kc,vc,gate,group,ctrl,ring);
            execute(pp);
            for(int i=0;i<D*B;i++)if(!(std::abs(base[i]-group[i])<.0001f) || (i>=ctrl[1]*D && group[i]!=0))
                throw std::runtime_error("grouped attention mismatch");
        }
        sycl::free(query,q);sycl::free(gate,q);sycl::free(base,q);sycl::free(group,q);
        sycl::free(kc,q);sycl::free(vc,q);sycl::free(ctrl,q);
        std::cout<<"grouped heads, padding, sliding and second wrap PASS"<<std::endl;
    }
};
}
int main(){
 sycl::queue q{sycl::gpu_selector_v,sycl::property::queue::in_order{}};
 muse::NativeGraphChecks::run(q);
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