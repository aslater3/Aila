// Standalone: icpx -fsycl -O2 -Isrc tests/models/MuseOpsTest.cpp src/models/MuseOps.cpp -o MuseOpsTest
#include "models/MuseOps.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static void close(float got, double expected, double tol=3e-5) {
    if (!std::isfinite(got) || std::abs(got-expected) > tol*(1+std::abs(expected)))
        throw std::runtime_error("accuracy mismatch: got="+std::to_string(got)+" expected="+std::to_string(expected));
}
template<class T> struct Usm {
    sycl::queue& q; T* p;
    Usm(sycl::queue& q_, size_t n):q(q_),p(sycl::malloc_shared<T>(n,q)) {
        if (!p) throw std::bad_alloc();
    }
    ~Usm() { sycl::free(p,q); }
    T& operator[](size_t i) { return p[i]; }
};
static void test_elementwise(sycl::queue& q) {
    constexpr int n=517;
    Usm<float> x(q,n), w(q,n), y(q,n), up(q,n);
    std::vector<float> original(n);
    double sum=0;
    for (int i=0;i<n;++i) { original[i]=x[i]=std::sin(i*0.13f); w[i]=(i%9-4)*0.1f; up[i]=std::cos(i*0.11f); sum+=double(x[i])*x[i]; }
    muse::norm(q,x.p,w.p,y.p,n,1e-5f);
    muse::norm(q,x.p,w.p,x.p,n,1e-5f);
    q.wait_and_throw();
    for(int i=0;i<n;++i) { const double expected=original[i]/std::sqrt(sum/n+1e-5)*(1+w[i]); close(y[i],expected); close(x[i],expected); }
    muse::add(q,x.p,y.p,n,0.37f); q.wait_and_throw();
    for(int i=0;i<n;++i) close(x[i],double(y[i])*1.37);
    for(int i=0;i<n;++i) x[i]=original[i];
    muse::silu(q,x.p,up.p,n); q.wait_and_throw();
    for(int i=0;i<n;++i) close(x[i],original[i]/(1+std::exp(-double(original[i])))*up[i]);
    for(int i=0;i<n;++i) x[i]=(i-n/2)*5.0f;
    muse::output_scale(q,x.p,n); q.wait_and_throw();
    for(int i=0;i<n;++i) close(x[i],20*std::tanh((i-n/2)*5.0*0.19611613513818404/20));
    std::fill_n(x.p,n,0.f); muse::norm(q,x.p,w.p,x.p,n,1e-8f); q.wait_and_throw();
    for(int i=0;i<n;++i) close(x[i],0);
}
static void test_attention(sycl::queue& queue, bool sliding, int capacity, int pos) {
    Usm<float> q(queue,4096), k(queue,256), v(queue,256), out(queue,4096), scratch(queue,32*capacity+1);
    Usm<sycl::half> kc(queue,size_t(capacity)*256+1), vc(queue,size_t(capacity)*256+1);
    std::vector<float> rq(4096),rk(256);
    for(int i=0;i<4096;++i) rq[i]=q[i]=0.5f*std::sin(i*0.07f+pos*0.01f);
    for(int i=0;i<256;++i) { rk[i]=k[i]=0.3f*std::cos(i*0.17f); v[i]=std::sin(i*0.3f); }
    for(int t=0;t<capacity;++t) for(int d=0;d<256;++d) {
        kc[t*256+d]=sycl::half(0.2f*std::sin(t*0.03f+d*0.11f));
        vc[t*256+d]=sycl::half(std::cos(t*0.05f+d*0.09f));
    }
    kc[size_t(capacity)*256]=sycl::half(42); vc[size_t(capacity)*256]=sycl::half(42); scratch[32*capacity]=42;
    auto transform=[&](std::vector<float>& x,int heads,double multiplier) {
        for(int h=0;h<heads;++h) {
            double ss=0; for(int d=0;d<128;++d) ss+=double(x[h*128+d])*x[h*128+d];
            const double scale=multiplier/std::sqrt(ss/128+1e-5);
            for(int d=0;d<64;++d) {
                double a=x[h*128+d]*scale,b=x[h*128+d+64]*scale;
                if(sliding) { const float inv=1.0f/std::pow(500000.0f,float(d)/64.0f); const double angle=float(pos)*inv,c=std::cos(angle),s=std::sin(angle); const double tmp=a*c-b*s; b=b*c+a*s; a=tmp; }
                x[h*128+d]=float(a); x[h*128+d+64]=float(b);
            }
        }
    };
    transform(rq,32,3.87); transform(rk,2,1);
    muse::attention(queue,q.p,k.p,v.p,kc.p,vc.p,out.p,pos,sliding,capacity,scratch.p);
    queue.wait_and_throw();
    for(int i=0;i<4096;++i) close(q[i],rq[i],2e-4);
    for(int i=0;i<256;++i) close(k[i],rk[i],2e-4);
    const int slot=sliding?pos%capacity:pos;
    for(int d=0;d<256;++d) { close(float(kc[slot*256+d]),rk[d],7e-4); close(float(vc[slot*256+d]),float(sycl::half(v[d])),0); }
    const int count=std::min(pos+1,capacity),first=pos+1-count;
    std::vector<double> probs(count);
    for(int h=0;h<32;++h) {
        double mx=-1e100;
        for(int t=0;t<count;++t) {
            const int token=sliding?(first+t)%capacity:t;
            double dot=0;
            for(int d=0;d<128;++d) {
                const int i=(h/16)*128+d;
                // Independent current-token reference; previous tokens are fixture half values.
                const double key=token==slot?float(sycl::half(rk[i])):float(sycl::half(0.2f*std::sin(token*0.03f+i*0.11f)));
                dot+=rq[h*128+d]*key;
            }
            probs[t]=dot/std::sqrt(128.0); mx=std::max(mx,probs[t]);
        }
        double total=0; for(auto& p:probs) { p=std::exp(p-mx); total+=p; }
        for(int d=0;d<128;++d) {
            double result=0;
            for(int t=0;t<count;++t) {
                const int token=sliding?(first+t)%capacity:t,i=(h/16)*128+d;
                const double value=token==slot?float(sycl::half(v[i])):float(sycl::half(std::cos(token*0.05f+i*0.09f)));
                result+=probs[t]/total*value;
            }
            close(out[h*128+d],result,5e-4);
        }
    }
    close(float(kc[size_t(capacity)*256]),42,0); close(float(vc[size_t(capacity)*256]),42,0); close(scratch[32*capacity],42,0);
    std::cout<<"attention "<<(sliding?"sliding":"full")<<" capacity="<<capacity<<" pos="<<pos<<" PASS\n";
}
static void test_batch(sycl::queue& q,bool sliding){
    constexpr int B=32, D=4096, K=256;
    Usm<float> x(q,B*D),y(q,B*D),k(q,B*K),v(q,B*K),kk(q,B*K),o(q,B*D),r(q,B*D),s(q,B*32*B);
    Usm<sycl::half> kc(q,B*K),vc(q,B*K);
    for(int i=0;i<B*D;i++) x[i]=y[i]=std::sin(i*.033f);
    for(int i=0;i<B*K;i++){ k[i]=kk[i]=std::cos(i*.017f);v[i]=std::sin(i*.0017f); }
    muse::attention(q,x.p,k.p,v.p,kc.p,vc.p,o.p,0,sliding,B,s.p,B);
    for(int t=0;t<B;t++) muse::attention(q,y.p+t*D,kk.p+t*K,v.p+t*K,kc.p,vc.p,r.p+t*D,t,sliding,B,s.p);
    q.wait_and_throw();
    for(int i=0;i<B*D;i++) close(o[i],r[i]);
    std::cout<<"causal batch parity sliding="<<sliding<<" PASS\n";
}
static void test_selection(sycl::queue& q){
    constexpr int n=202048;
    Usm<float> logits(q,n);Usm<int> tmp(q,(n+255)/256+1);
    std::fill_n(logits.p,n,-7.f);
    logits[n-1]=logits[257]=2.f;
    if(muse::gpu_argmax(q,logits.p,n,tmp.p)!=257)throw std::runtime_error("tie");
    for(unsigned bits:{0x7fc00000u,0xff800000u,0x7f800000u}){
        logits[123456]=sycl::bit_cast<float>(bits);
        if(muse::gpu_argmax(q,logits.p,n,tmp.p)!=-1)throw std::runtime_error("nonfinite");
    }
    std::cout<<"FP32 argmax tie/NaN/Inf PASS\n";
}
static void test_ring(sycl::queue& q){
    constexpr int B=32,D=4096,K=256,W=2048,P=W+B;
    Usm<float> x(q,B*D),y(q,B*D),k(q,B*K),v(q,B*K),kk(q,B*K),o(q,B*D),r(q,B*D),s(q,B*32*W);
    Usm<sycl::half> kc(q,P*K),vc(q,P*K),sk(q,W*K),sv(q,W*K);
    for(int pos:{2047,2048,2049,2079,4159}){
        for(int t=std::max(0,pos-W);t<pos;t++)for(int j=0;j<K;j++){
            kc[(t%P)*K+j]=sk[(t%W)*K+j]=std::sin(.003f*(t*K+j));
            vc[(t%P)*K+j]=sv[(t%W)*K+j]=std::cos(.007f*(t*K+j));
        }
        for(int i=0;i<B*D;i++)x[i]=y[i]=std::sin(i*.033f);
        for(int i=0;i<B*K;i++){k[i]=kk[i]=std::cos(i*.017f);v[i]=std::sin(i*.0017f);}
        muse::attention(q,x.p,k.p,v.p,kc.p,vc.p,o.p,pos,true,W,s.p,B,B);
        for(int t=0;t<B;t++)muse::attention(q,y.p+t*D,kk.p+t*K,v.p+t*K,sk.p,sv.p,r.p+t*D,pos+t,true,W,s.p);
        q.wait_and_throw();
        for(int i=0;i<B*D;i++)close(o[i],r[i]);
        std::cout<<"guarded ring vs serial pos="<<pos<<" PASS\n";
    }
}
int main() {
    try {
        sycl::queue q(sycl::default_selector_v,sycl::property::queue::in_order{});
        std::cout<<q.get_device().get_info<sycl::info::device::name>()<<"\n";
        test_selection(q);test_ring(q);test_elementwise(q);
        test_batch(q,false); test_batch(q,true);
        test_attention(q,false,8,0); test_attention(q,false,8,5);
        test_attention(q,true,4,0); test_attention(q,true,4,7);
        test_attention(q,true,2048,2047); test_attention(q,true,2048,2048); test_attention(q,true,2048,4097);
        bool rejected=false;
        try { muse::attention(q,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,8,false,8,nullptr); }
        catch(const std::invalid_argument&) { rejected=true; }
        if(!rejected) throw std::runtime_error("invalid full-cache position accepted");
        std::cout<<"MuseOps PASS (elementwise, in-place RMSNorm, 7 attention cases, guards, invalid position)\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
}
