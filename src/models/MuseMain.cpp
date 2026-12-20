// Linux text-only Muse Glimmer 1.5 backend. One sequence per in-order SYCL queue.
#include "models/MuseMatvec.hpp"
#include "models/MuseOps.hpp"
#include "models/MuseNativePP.hpp"
#include "utils/DxgiMemory.hpp"
#include <simdjson.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
#include <set>
namespace fs=std::filesystem;
namespace muse {
using namespace std;
constexpr int H=6656,Q=4096,K=256,F=19968,V=202048,L=52;
constexpr size_t MiB=1ull<<20;
struct Pool {
    bool profile=getenv("AILA_MUSE_PROFILE")!=nullptr;
    sycl::queue q{sycl::gpu_selector_v,[](sycl::exception_list es){for(auto& e:es)rethrow_exception(e);},profile?sycl::property_list{sycl::property::queue::in_order{},sycl::property::queue::enable_profiling{}}:sycl::property_list{sycl::property::queue::in_order{}}};
    vector<void*> pointers;
    size_t used=0;
    template<class T> T* alloc(size_t n){
        auto p=sycl::malloc_device<T>(n,q);
        if(!p)throw bad_alloc();
        pointers.push_back(p);used+=n*sizeof(T);return p;
    }
    ~Pool(){q.wait();for(auto p:pointers)sycl::free(p,q);}
};
struct Layer {
    const Block *q,*k,*v,*g,*o,*gate,*up,*down;
    const float *input,*post,*preFF,*postFF;
    sycl::half *kc,*vc;
    int capacity;
};
struct Model {
    Pool pool;
    NativePP pp;
    const bool accelerated=getenv("AILA_MUSE_XMX") && string(getenv("AILA_MUSE_XMX"))=="1";
    sycl::queue& queue=pool.q;
    fs::path root;
    simdjson::dom::parser parser;
    simdjson::dom::element index;
    ifstream embeddings;
    array<Layer,L> layers;
    const Block *head;
    float *finalNorm,*x,*z,*tmp,*query,*key,*value,*gate,*attentionOut,*a,*b,*scratch,*logits;
    vector<float> cpuLogits=vector<float>(V);
    array<float,32*H> embedding{};
    array<Block,H/64> packed{};
    void shape(const string& name,int rows,int cols){
        auto arr=index[name+".weight"].get_array().value();
        if(arr.size()!=size_t(cols?2:1) || arr.at(0).get_int64().value()!=rows || (cols && arr.at(1).get_int64().value()!=cols))throw runtime_error("invalid dimensions: "+name);
        size_t bytes=cols?size_t(rows)*(cols/64)*sizeof(Block):rows*sizeof(float);
        if(fs::file_size(root/(name+".weight.bin"))!=bytes)throw runtime_error("invalid size: "+name);
    }
    template<class T> T* load(string name,int rows,int cols=0){
        shape(name,rows,cols);
        size_t count=cols?size_t(rows)*(cols/64):rows;
        auto dev=pool.alloc<T>(count);
        ifstream input(root/(name+".weight.bin"),ios::binary);
        vector<char> chunk(min(count*sizeof(T),16*MiB));
        for(size_t j=0;j<count*sizeof(T);j+=chunk.size()){
            auto n=min(chunk.size(),count*sizeof(T)-j);
            if(!input.read(chunk.data(),n))throw runtime_error("read failed: "+name);
            queue.memcpy(reinterpret_cast<char*>(dev)+j,chunk.data(),n).wait_and_throw();
        }
        return dev;
    }
    explicit Model(fs::path path,int ctx):root(path),embeddings(root/"embed_tokens.weight.bin",ios::binary){
        simdjson::dom::parser cp;
        auto config=cp.load((root/"config.json").string()).value();
        auto text=config["text_config"].value();
        if(config["model_type"].get_string().value()!="muse_glimmer" || text["num_hidden_layers"].get_int64().value()!=L || text["hidden_size"].get_int64().value()!=H || text["sliding_window"].get_int64().value()!=2048 || text["num_key_value_heads"].get_int64().value()!=2 || text["head_dim"].get_int64().value()!=128)throw runtime_error("expected Muse Glimmer 1.5 30B");
        index=parser.load((root/"index.json").string()).value();
        if(accelerated){pp.init(queue);cerr<<"Native Level Zero DG2 XMX prefill (32 rows)"<<endl;}
        shape("embed_tokens",V,H);
        size_t estimate=(size_t(H)*(3*Q+2*K+3*F)*L+size_t(V)*H)/64*sizeof(Block)+size_t(13*ctx+39*min(ctx,2048))*K*4+32*MiB+size_t(32)*32*ctx*sizeof(float);
        aila::EnsureLocalVramMonitorInitialized();auto budget=aila::QueryDxgiLocalVram();
        cerr<<queue.get_device().get_info<sycl::info::device::name>()<<" need MiB="<<estimate/MiB<<" available MiB="<<budget.availableBytes/MiB<<endl;
        if(!budget.valid || estimate+384*MiB>budget.availableBytes)throw runtime_error("insufficient verified free GPU memory; stop other inference or reduce context");
        for(int i=0;i<L;i++){
            auto& l=layers[i];string p="layers."+to_string(i)+".";
            if(text["layer_types"].at(i).get_string().value()!=(i%4==3?"full_attention":"sliding_attention"))throw runtime_error("attention schedule mismatch");
            l.input=load<float>(p+"input_layernorm",H);l.post=load<float>(p+"post_attention_layernorm",H);
            l.preFF=load<float>(p+"pre_feedforward_layernorm",H);l.postFF=load<float>(p+"post_feedforward_layernorm",H);
            l.q=load<Block>(p+"self_attn.q_proj",Q,H);l.k=load<Block>(p+"self_attn.k_proj",K,H);
            l.v=load<Block>(p+"self_attn.v_proj",K,H);l.g=load<Block>(p+"self_attn.gate_proj",Q,H);
            l.o=load<Block>(p+"self_attn.o_proj",H,Q);l.gate=load<Block>(p+"mlp.gate_proj",F,H);
            l.up=load<Block>(p+"mlp.up_proj",F,H);l.down=load<Block>(p+"mlp.down_proj",H,F);
            l.capacity=i%4==3?ctx:min(ctx,2048);
            l.kc=pool.alloc<sycl::half>(l.capacity*K);l.vc=pool.alloc<sycl::half>(l.capacity*K);
        }
        head=load<Block>("lm_head",V,H);finalNorm=load<float>("norm",H);
        x=pool.alloc<float>(32*H);z=pool.alloc<float>(32*H);tmp=pool.alloc<float>(32*H);
        query=pool.alloc<float>(32*Q);key=pool.alloc<float>(32*K);value=pool.alloc<float>(32*K);
        gate=pool.alloc<float>(32*Q);attentionOut=pool.alloc<float>(32*Q);
        a=pool.alloc<float>(32*F);b=pool.alloc<float>(32*F);scratch=pool.alloc<float>(32*32*ctx);logits=pool.alloc<float>(V);
        cerr<<"resident MiB="<<pool.used/MiB<<endl;
    }
    template<int B> int step(const int* tokens,int pos,bool predict,int valid=B){
        for(int batch=0;batch<B;batch++){
        int token=tokens[min(batch,valid-1)];
        embeddings.seekg(size_t(token)*sizeof(packed));
        if(!embeddings.read(reinterpret_cast<char*>(packed.data()),sizeof(packed)))throw runtime_error("invalid embedding");
        float ss=0;
        for(int i=0;i<H;i++){
            auto& w=packed[i/64];int code=(w.codes[i%32]>>(i%64<32?0:4))&15;
            float t=code*float(w.scale)+float(w.bias);embedding[i+batch*H]=t;ss+=t*t;
        }
        float gain=1.f/sqrtf(ss/H+1e-5f);for(int j=0;j<H;j++)embedding[batch*H+j]*=gain;
        }
        queue.memcpy(x,embedding.data(),B*H*sizeof(float));
        const bool trace=B!=32 && pool.profile && (pos==0 || (B==1 && predict));
        static thread_local std::array<sycl::event,8> ev;
        auto prof=[&](int i,sycl::event e){if(trace)ev[i]=e;};
        for(int i=0;i<L;i++){
            const auto& l=layers[i];
            norm(queue,x,l.input,z,H,1e-5f,B);
            if constexpr(B==32)pp.run(queue,{{l.q,z,query,Q,H},{l.k,z,key,K,H},{l.v,z,value,K,H},{l.g,z,gate,Q,H}});
            else prof(0,project<B,true>(queue,l.q,z,query,Q,H,l.k,l.v,l.g,key,value,gate));
            // Only write a whole block when it cannot evict a key needed by an earlier row.
            if(pos+B<=l.capacity)attention(queue,query,key,value,l.kc,l.vc,attentionOut,pos,i%4!=3,l.capacity,scratch,B);
            else for(int t=0;t<B;t++)attention(queue,query+t*Q,key+t*K,value+t*K,l.kc,l.vc,attentionOut+t*Q,pos+t,i%4!=3,l.capacity,scratch);
            auto out=attentionOut;auto gates=gate;
            queue.parallel_for(sycl::range<1>(B*Q),[=](sycl::id<1> j){out[j]/=1.f+sycl::exp(-gates[j]);});
            if constexpr(B==32)pp.run(queue,{{l.o,attentionOut,tmp,H,Q}});
            else prof(4,project<B>(queue,l.o,attentionOut,tmp,H,Q));
            norm(queue,tmp,l.post,z,H,1e-8f,B);add(queue,x,z,B*H,1.f);
            norm(queue,x,l.preFF,z,H,1e-5f,B);
            if constexpr(B==32)pp.run(queue,{{l.gate,z,a,F,H},{l.up,z,b,F,H}});
            else {prof(5,project<B>(queue,l.gate,z,a,F,H));prof(6,project<B>(queue,l.up,z,b,F,H));}
            silu(queue,a,b,B*F);
            if constexpr(B==32)pp.run(queue,{{l.down,a,tmp,H,F}});
            else prof(7,project<B>(queue,l.down,a,tmp,H,F));
            if(trace && i==24){
                ev[7].wait_and_throw();cerr<<"layer24 batch="<<B<<" QKVG,O,gate,up,down_us=";
                for(int j:{0,4,5,6,7})cerr<<(ev[j].get_profiling_info<sycl::info::event_profiling::command_end>()-ev[j].get_profiling_info<sycl::info::event_profiling::command_start>())/1000.0<<',';
                cerr<<endl;if(B==1)pool.profile=false;
            }
            norm(queue,tmp,l.postFF,z,H,1e-8f,B);add(queue,x,z,B*H,1.f);
        }
        if(!predict){queue.wait_and_throw();return -1;}
        // Final RMSNorm uses raw gain, unlike the decoder's centered gains.
        auto res=x+(valid-1)*H;auto normalized=z;auto gainW=finalNorm;
        queue.parallel_for(sycl::nd_range<1>(256,256),[=](sycl::nd_item<1> it){
            int lane=it.get_local_linear_id();float s=0;
            for(int i=lane;i<H;i+=256)s+=res[i]*res[i];
            float inv=sycl::rsqrt(sycl::reduce_over_group(it.get_group(),s,sycl::plus<float>())/H+1e-5f);
            for(int i=lane;i<H;i+=256)normalized[i]=res[i]*inv*gainW[i];
        });
        project(queue,head,z,logits,V,H);
        queue.memcpy(cpuLogits.data(),logits,sizeof(float)*V).wait_and_throw();
        // Positive output multiplier and tanh softcap preserve greedy argmax.
        int best=0;
        for(int j=0;j<V;j++){
            if(!isfinite(cpuLogits[j]))throw runtime_error("nonfinite logit");
            if(cpuLogits[j]>cpuLogits[best])best=j;
        }
        return best;
    }
};
}
int main(int argc,char**argv)try{
    using namespace std;using namespace muse;
    if(argc<3)throw runtime_error("usage: AilaMuse MODEL_DIR CONTEXT [STOP_ID ...]");
    int ctx=stoi(argv[2]);if(ctx<1||ctx>32768)throw runtime_error("context must be 1..32768");
    set<int> stop{200001,200008};for(int i=3;i<argc;i++)stop.insert(stoi(argv[i]));
    Model model(argv[1],ctx);cout<<"READY"<<endl;
    string line;vector<int> history;
    const bool reuse=!getenv("AILA_MUSE_COLD");
    while(getline(cin,line)){
        istringstream row(line);int n=0,id;row>>n;vector<int> ids;
        while(row>>id)ids.push_back(id);
        if(!row.eof()||n<1||n>ctx||ids.empty()||ids.size()+n>size_t(ctx)||any_of(ids.begin(),ids.end(),[](int v){return v<0||v>=V;})){
            cout<<"ERROR invalid prompt or context limit"<<endl;continue;
        }
        using Clock=chrono::steady_clock;auto start=Clock::now();int pos=0;
        // Causal states are reusable until sliding layers have evicted earlier keys.
        if(reuse && history.size()<=2048){
            while(pos<int(history.size()) && pos+1<int(ids.size()) && history[pos]==ids[pos])++pos;
        }
        const int cached=pos;
        while(pos<int(ids.size())){
            if(model.accelerated && pos+32<=int(ids.size())){id=model.step<32>(ids.data()+pos,pos,pos+32==int(ids.size()));pos+=32;}
            // Pad only inside unused KV slots. Causal attention excludes future
            // rows, and the next real token overwrites the first padded slot.
            else if(model.accelerated && int(ids.size())-pos>=3 && pos+32<=min(ctx,2048)){
                int valid=int(ids.size())-pos;
                id=model.step<32>(ids.data()+pos,pos,true,valid);pos+=valid;
            }
            else if(pos+8<=int(ids.size())){id=model.step<8>(ids.data()+pos,pos,pos+8==int(ids.size()));pos+=8;}
            else {id=model.step<1>(ids.data()+pos,pos,pos+1==int(ids.size()));pos++;}
        }
        auto first=Clock::now();int emitted=0;
        while(!stop.count(id)){
            cout<<"T "<<id<<endl;if(++emitted>=n)break;
            id=model.step<1>(&id,pos++,true);
        }
        history=ids;
        // Generated tokens also advance the ring. Never reuse a wrapped cache.
        if(pos>2048)history.clear();
        cerr<<"cached="<<cached<<" prompt="<<ids.size()<<" first_s="<<chrono::duration<double>(first-start).count()<<" emitted="<<emitted<<" subsequent_s="<<chrono::duration<double>(Clock::now()-first).count()<<endl;
        cout<<"DONE"<<endl;
    }
    return 0;
}catch(const std::exception& e){std::cerr<<"AilaMuse: "<<e.what()<<std::endl;return 1;}