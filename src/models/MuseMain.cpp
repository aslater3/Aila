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
    const bool replay=accelerated && getenv("AILA_MUSE_REPLAY") && string(getenv("AILA_MUSE_REPLAY"))=="1";
    const bool paired=getenv("AILA_MUSE_PAIR") && string(getenv("AILA_MUSE_PAIR"))=="1";
    const bool lookup=getenv("AILA_MUSE_LOOKUP") && string(getenv("AILA_MUSE_LOOKUP"))=="1";
    static int option(const char* key,int fallback,std::initializer_list<int> options){
        const char* raw=getenv(key);if(!raw)return fallback;
        for(int x:options)if(to_string(x)==raw)return x;
        throw invalid_argument(string("invalid ")+key);
    }
    const bool native=option("AILA_MUSE_NATIVE",0,{0,1});
    const int width=native?option("AILA_MUSE_TILE",64,{32,64,128}):32;
    const int split=option("AILA_MUSE_SPLIT",8,{2,4,8});
    const int verifyRows=native?option("AILA_MUSE_VERIFY",8,{2,4,8,16}):8;
    const int guard=width;
    int* argScratch{};
    fs::path root;
    simdjson::dom::parser parser;
    simdjson::dom::element index;
    ifstream embeddings;
    array<Layer,L> layers;
    const Block *head;
    float *finalNorm,*x,*z,*tmp,*query,*key,*value,*gate,*attentionOut,*a,*b,*scratch,*logits;
    vector<float> cpuLogits=vector<float>(V);
    vector<float> embedding=vector<float>(width*H);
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
        if constexpr(is_same_v<T,Block>){
            if(native){
                // One tiled host strip at a time; no second device weight copy.
                int nk=cols/64;
                if(rows%8 || cols%64)throw runtime_error("invalid striped shape");
                vector<Block> raw(256*nk),stripe(256*nk);
                for(int base=0;base<rows;base+=256){
                    int nr=min(rows-base,256);size_t bytes=size_t(nr)*nk*sizeof(Block);
                    if(!input.read(reinterpret_cast<char*>(raw.data()),bytes))throw runtime_error("striped read failed");
                    for(int i=0;i<nr;i+=8)for(int k=0;k<nk;k++)for(int lane=0;lane<8;lane++)
                        stripe[i*nk+k*8+lane]=raw[(i+lane)*nk+k];
                    queue.memcpy(dev+size_t(base)*nk,stripe.data(),bytes).wait_and_throw();
                }
                return dev;
            }
        }
        vector<char> chunk(min(count*sizeof(T),16*MiB));
        for(size_t j=0;j<count*sizeof(T);j+=chunk.size()){
            auto n=min(chunk.size(),count*sizeof(T)-j);
            if(!input.read(chunk.data(),n))throw runtime_error("read failed: "+name);
            queue.memcpy(reinterpret_cast<char*>(dev)+j,chunk.data(),n).wait_and_throw();
        }
        return dev;
    }
    explicit Model(fs::path path,int ctx):root(path),embeddings(root/"embed_tokens.weight.bin",ios::binary){
        if(native && (!replay || paired))throw runtime_error("native requires XMX=1 REPLAY=1 PAIR=0");
        if(native)cerr<<"Native striped graph tile="<<width<<" split="<<split<<" verify="<<verifyRows<<endl;
        if(lookup && paired)throw runtime_error("lookup requires serial reference arithmetic");
        if(paired)cerr<<"Glimmer paired Q4 decode enabled"<<endl;
        simdjson::dom::parser cp;
        auto config=cp.load((root/"config.json").string()).value();
        auto text=config["text_config"].value();
        if(config["model_type"].get_string().value()!="muse_glimmer" || text["num_hidden_layers"].get_int64().value()!=L || text["hidden_size"].get_int64().value()!=H || text["sliding_window"].get_int64().value()!=2048 || text["num_key_value_heads"].get_int64().value()!=2 || text["head_dim"].get_int64().value()!=128)throw runtime_error("expected Muse Glimmer 1.5 30B");
        index=parser.load((root/"index.json").string()).value();
        if(accelerated){pp.init(queue);cerr<<"Native Level Zero DG2 XMX prefill ("<<width<<" rows)"<<endl;}
        shape("embed_tokens",V,H);
        size_t estimate=(size_t(H)*(3*Q+2*K+3*F)*L+size_t(V)*H)/64*sizeof(Block)+size_t(13*ctx+39*(min(ctx,2048)+guard))*K*4+(native?80*MiB:32*MiB+size_t(32)*32*ctx*sizeof(float));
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
            l.kc=pool.alloc<sycl::half>((l.capacity+(i%4==3?0:guard))*K);l.vc=pool.alloc<sycl::half>((l.capacity+(i%4==3?0:guard))*K);
        }
        head=load<Block>("lm_head",V,H);finalNorm=load<float>("norm",H);
        x=pool.alloc<float>(width*H);z=pool.alloc<float>(width*H);tmp=pool.alloc<float>(width*H);
        query=pool.alloc<float>(width*Q);key=pool.alloc<float>(width*K);value=pool.alloc<float>(width*K);
        gate=pool.alloc<float>(width*Q);attentionOut=pool.alloc<float>(width*Q);
        a=pool.alloc<float>(width*F);b=pool.alloc<float>(width*F);scratch=native?nullptr:pool.alloc<float>(32*32*ctx);logits=pool.alloc<float>((lookup?verifyRows:1)*V);
        argScratch=pool.alloc<int>(16*((V+255)/256+1));
        if(replay)cerr<<"Glimmer full tile replay enabled"<<endl;
        cerr<<"resident MiB="<<pool.used/MiB<<endl;
    }
    template<int B> sycl::event dense(const Block* w,const float* in,float* out,int rows,int cols){
        if constexpr(B==1)if(paired)return project_pair(queue,w,in,out,rows,cols);
        return project<B>(queue,w,in,out,rows,cols);
    }
    void prepare(const int* tokens,int B,int valid){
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
    }
    int graph(const int* tokens,int pos,int batch,int valid,bool predict,int* verified=nullptr){
        if(!native || valid<1 || valid>batch || batch>width || (verified && batch!=verifyRows))
            throw runtime_error("bad native batch");
        prepare(tokens,batch,valid);
        return pp.replay(*this,pos,valid,batch,predict,verified);
    }
    template<int B> int step(const int* tokens,int pos,bool predict,int valid=B,int* verify=nullptr){
        if(verify && (!lookup || B!=8 || valid!=8))throw runtime_error("invalid verifier batch");
        prepare(tokens,B,valid);
        if(B==32 && replay)pp.replay(*this,pos,valid,B,predict,nullptr);
        else {
            queue.memcpy(x,embedding.data(),B*H*sizeof(float));
            const bool trace=B!=32 && pool.profile && (pos==0 || (B==1 && predict));
            static thread_local std::array<sycl::event,8> ev;
            auto prof=[&](int i,sycl::event e){if(trace)ev[i]=e;};
            for(int i=0;i<L;i++){
                const auto& l=layers[i];
                norm(queue,x,l.input,z,H,1e-5f,B);
                if constexpr(B==32)pp.run(queue,{{l.q,z,query,Q,H},{l.k,z,key,K,H},{l.v,z,value,K,H},{l.g,z,gate,Q,H}});
                else prof(0,project<B,true>(queue,l.q,z,query,Q,H,l.k,l.v,l.g,key,value,gate));
                // Keep the logical mask unchanged; padded rows never reach KV.
                attention(queue,query,key,value,l.kc,l.vc,attentionOut,pos,i%4!=3,l.capacity,scratch,valid,i%4==3?0:32);
                auto out=attentionOut;auto gates=gate;
                queue.parallel_for(sycl::range<1>(B*Q),[=](sycl::id<1> j){if(j[0]<size_t(valid)*Q)out[j]/=1.f+sycl::exp(-gates[j]);else out[j]=0;});
                if constexpr(B==32)pp.run(queue,{{l.o,attentionOut,tmp,H,Q}});
                else prof(4,dense<B>(l.o,attentionOut,tmp,H,Q));
                norm(queue,tmp,l.post,z,H,1e-8f,B);add(queue,x,z,B*H,1.f);
                norm(queue,x,l.preFF,z,H,1e-5f,B);
                if constexpr(B==32)pp.run(queue,{{l.gate,z,a,F,H},{l.up,z,b,F,H}});
                else {prof(5,dense<B>(l.gate,z,a,F,H));prof(6,dense<B>(l.up,z,b,F,H));}
                silu(queue,a,b,B*F);
                if constexpr(B==32)pp.run(queue,{{l.down,a,tmp,H,F}});
                else prof(7,dense<B>(l.down,a,tmp,H,F));
                if(trace && i==24){
                    ev[7].wait_and_throw();cerr<<"layer24 batch="<<B<<" QKVG,O,gate,up,down_us=";
                    for(int j:{0,4,5,6,7})cerr<<(ev[j].get_profiling_info<sycl::info::event_profiling::command_end>()-ev[j].get_profiling_info<sycl::info::event_profiling::command_start>())/1000.0<<',';
                    cerr<<endl;if(B==1)pool.profile=false;
                }
                norm(queue,tmp,l.postFF,z,H,1e-8f,B);add(queue,x,z,B*H,1.f);
            }
        }
        if(!predict){queue.wait_and_throw();return -1;}
        // Final RMSNorm uses raw gain, unlike the decoder's centered gains.
        const int heads=verify?8:1;
        auto res=x+(valid-heads)*H;auto normalized=z;auto gainW=finalNorm;
        queue.parallel_for(sycl::nd_range<1>(256*heads,256),[=](sycl::nd_item<1> it){
            int lane=it.get_local_linear_id(),off=it.get_group_linear_id()*H;float s=0;
            for(int i=lane;i<H;i+=256)s+=res[off+i]*res[off+i];
            float inv=sycl::rsqrt(sycl::reduce_over_group(it.get_group(),s,sycl::plus<float>())/H+1e-5f);
            for(int i=lane;i<H;i+=256)normalized[off+i]=res[off+i]*inv*gainW[i];
        });
        if(verify){
            project<8>(queue,head,z,logits,V,H);
            for(int i=0;i<8;i++){
                verify[i]=gpu_argmax(queue,logits+i*V,V,argScratch);
                if(verify[i]<0 || verify[i]>=V)throw runtime_error("nonfinite verifier logits");
            }
            return verify[0];
        }
        dense<1>(head,z,logits,V,H);
        if(replay){
            int best=gpu_argmax(queue,logits,V,argScratch);
            if(best<0 || best>=V)throw runtime_error("nonfinite logit");
            return best;
        }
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
            if(model.native){
                int remaining=int(ids.size())-pos;
                int batch=remaining==1?1:model.width;
                int valid=min(remaining,batch);
                id=model.graph(ids.data()+pos,pos,batch,valid,valid==remaining);pos+=valid;
            }
            else if(model.accelerated && pos+32<=int(ids.size())){id=model.step<32>(ids.data()+pos,pos,pos+32==int(ids.size()));pos+=32;}
            // Pad only inside unused KV slots. Causal attention excludes future
            // rows, and the next real token overwrites the first padded slot.
            else if(model.accelerated && int(ids.size())-pos>=3 && (model.replay || pos+32<=min(ctx,2048))){
                int valid=int(ids.size())-pos;
                id=model.step<32>(ids.data()+pos,pos,true,valid);pos+=valid;
            }
            else if(pos+8<=int(ids.size())){id=model.step<8>(ids.data()+pos,pos,pos+8==int(ids.size()));pos+=8;}
            else {id=model.step<1>(ids.data()+pos,pos,pos+1==int(ids.size()));pos++;}
        }
        auto first=Clock::now();int emitted=0;
        // The pending ID is emitted but not yet in KV. Only commit processed
        // inputs up to the first rejected prediction. Later slots are masked
        // by pos and overwritten before reuse; 32 guard slots protect history.
        vector<int> sequence;
        if(model.lookup){sequence=ids;sequence.reserve(ids.size()+n);}
        int rounds=0,accepted=0,rejected=0;
        while(!stop.count(id)){
            cout<<"T "<<id<<endl;if(++emitted>=n)break;
            if(model.lookup){
                sequence.push_back(id);
                int end=int(sequence.size());
                const int span=model.verifyRows;
                if(n-emitted>=span && end>=span+2 && rejected<4){
                    int match=-1;
                    for(int j=end-span-2;j>=0;--j){
                        if(equal(sequence.end()-3,sequence.end(),sequence.begin()+j)){match=j+3;break;}
                    }
                    if(match>=0){
                        int draft[16]={id},pred[16];copy_n(sequence.data()+match,span-1,draft+1);
                        if(model.native)model.graph(draft,pos,span,span,true,pred);
                        else model.step<8>(draft,pos,true,8,pred);
                        ++rounds;
                        int k=0;
                        while(k<span-1 && pred[k]==draft[k+1] && !stop.count(pred[k])){
                            cout<<"T "<<pred[k]<<endl;sequence.push_back(pred[k]);++emitted;++k;
                        }
                        accepted+=k;rejected+=(k==0);pos+=k+1;id=pred[k];continue;
                    }
                }
            }
            id=model.native?model.graph(&id,pos,1,1,true):model.step<1>(&id,pos,true);
            ++pos;
        }
        if(model.lookup)cerr<<"lookup rounds="<<rounds<<" accepted="<<accepted<<" zero="<<rejected<<endl;
        history=ids;
        // Generated tokens also advance the ring. Never reuse a wrapped cache.
        if(pos>2048)history.clear();
        cerr<<"cached="<<cached<<" prompt="<<ids.size()<<" first_s="<<chrono::duration<double>(first-start).count()<<" emitted="<<emitted<<" subsequent_s="<<chrono::duration<double>(Clock::now()-first).count()<<endl;
        cout<<"DONE"<<endl;
    }
    return 0;
}catch(const std::exception& e){std::cerr<<"AilaMuse: "<<e.what()<<std::endl;return 1;}