#pragma once
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
namespace muse {
// One in-order producer and one dedicated Level Zero queue. Lists contain
// fixed USM addresses, never a prompt length or KV position.
class NativePP {
    friend struct NativeGraphChecks;
    ze_module_handle_t mod{};
    ze_kernel_handle_t kernel{};
    ze_command_queue_handle_t cq{};
    ze_context_handle_t ctx{};
    ze_device_handle_t dev{};
    sycl::queue* owner{};
    sycl::half* packed{};
    unsigned ordinal=0;
    using List=ze_command_list_handle_t;
    std::map<const void*,List> lists;
    static void check(ze_result_t r){if(r!=ZE_RESULT_SUCCESS)throw std::runtime_error("Muse Level Zero error "+std::to_string(unsigned(r)));}
    List tile{}; // non-owning recording cursor
    std::map<int,List> graphs;
    int *result{},*hostResult{};
    // Diagnostic-only ordered global timestamps: input, four phases per
    // layer, then optional head. Read only after the submission fence.
    uint64_t* stamps{};
    static constexpr int headStamp=2+4*52;
    double tickNs{};
    uint64_t stampMask{};
    void mark(unsigned index){
        if(!stamps)return;
        barrier();check(zeCommandListAppendWriteGlobalTimestamp(tile,stamps+index,nullptr,0,nullptr));barrier();
    }
    void report(int rows,int valid,int pos,bool head,double elapsed){
        auto us=[&](int i){return ((stamps[i+1]-stamps[i])&stampMask)*tickNs/1000.;};
        double phases[4]={};
        for(int i=1;i<headStamp-1;i++)phases[(i-1)%4]+=us(i);
        double total=((stamps[head?headStamp:headStamp-1]-stamps[0])&stampMask)*tickNs/1000.;
        std::fprintf(stderr,"trace rows=%d valid=%d pos=%d copy_us=%.2f qkvg_us=%.2f att_us=%.2f o_residual_us=%.2f mlp_us=%.2f head_us=%.2f graph_us=%.2f submit_fence_us=%.2f\n",
            rows,valid,pos,us(0),phases[0],phases[1],phases[2],phases[3],head?us(headStamp-1):0.,total,elapsed);
    }
    ze_fence_handle_t fence{};
    std::map<std::string,ze_kernel_handle_t> ops;
    int *control{},*hostControl{};
    float *hostInput{},*freq{};
    static constexpr size_t tileElements=128*6656;
    void barrier(){check(zeCommandListAppendBarrier(tile,nullptr,0,nullptr));}
    template<class... Args> void launch(const char* name,unsigned local,unsigned count,Args... args){
        auto& k=ops[name];
        if(!k){
            ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC};kd.pKernelName=name;
            check(zeKernelCreate(mod,&kd,&k));
            ze_kernel_properties_t props{ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES};
            check(zeKernelGetProperties(k,&props));
            if(props.numKernelArgs!=sizeof...(args))throw std::runtime_error("Glimmer kernel ABI mismatch");
            if(std::getenv("AILA_MUSE_ABI"))std::fprintf(stderr,"%s args=%u spill=%u private=%u\n",name,props.numKernelArgs,props.spillMemSize,props.privateMemSize);
            check(zeKernelSetGroupSize(k,local,1,1));
        }
        unsigned i=0;
        (check(zeKernelSetArgumentValue(k,i++,sizeof(args),&args)),...);
        ze_group_count_t grid{count,1,1};
        check(zeCommandListAppendLaunchKernel(tile,k,&grid,nullptr,0,nullptr));
    }
public:
    NativePP()=default;
    NativePP(const NativePP&)=delete;
    ~NativePP(){
        if(cq)zeCommandQueueSynchronize(cq,UINT64_MAX);
        for(auto [_,l]:lists)if(l)zeCommandListDestroy(l);
        for(auto [_,list]:graphs)if(list)zeCommandListDestroy(list);
        if(fence)zeFenceDestroy(fence);
        for(auto& entry:ops)if(entry.second)zeKernelDestroy(entry.second);
        if(owner){
            if(stamps)sycl::free(stamps,*owner);
            if(result)sycl::free(result,*owner);
            if(hostResult)sycl::free(hostResult,*owner);
            if(hostInput)sycl::free(hostInput,*owner);
            if(hostControl)sycl::free(hostControl,*owner);
            if(control)sycl::free(control,*owner);
            if(freq)sycl::free(freq,*owner);
        }
        if(kernel)zeKernelDestroy(kernel);
        if(mod)zeModuleDestroy(mod);
        if(cq)zeCommandQueueDestroy(cq);
        if(packed){owner->wait();sycl::free(packed,*owner);}
    }
    void init(sycl::queue& q){
        constexpr auto backend=sycl::backend::ext_oneapi_level_zero;
        ctx=sycl::get_native<backend>(q.get_context());dev=sycl::get_native<backend>(q.get_device());
        owner=&q;packed=sycl::malloc_device<sycl::half>(128*19968,q);
        if(!packed)throw std::bad_alloc();
        auto file=std::filesystem::read_symlink("/proc/self/exe").parent_path()/"MusePP.bin";
        std::ifstream in(file,std::ios::binary);
        std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)),{});
        if(bytes.empty())throw std::runtime_error("missing MusePP.bin");
        ze_module_desc_t md{ZE_STRUCTURE_TYPE_MODULE_DESC};md.format=ZE_MODULE_FORMAT_NATIVE;md.inputSize=bytes.size();md.pInputModule=bytes.data();
        check(zeModuleCreate(ctx,dev,&md,&mod,nullptr));
        ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC};kd.pKernelName="muse_pp";
        check(zeKernelCreate(mod,&kd,&kernel));check(zeKernelSetGroupSize(kernel,64,1,1));
        unsigned n=0;check(zeDeviceGetCommandQueueGroupProperties(dev,&n,nullptr));
        std::vector<ze_command_queue_group_properties_t> props(n);
        for(auto& p:props)p.stype=ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
        check(zeDeviceGetCommandQueueGroupProperties(dev,&n,props.data()));
        while(ordinal<n && !(props[ordinal].flags&ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE))++ordinal;
        if(ordinal==n)throw std::runtime_error("no compute queue");
        ze_command_queue_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};desc.ordinal=ordinal;desc.mode=ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        check(zeCommandQueueCreate(ctx,dev,&desc,&cq));
    }
    struct Op{const Block* w;const float* x;float* y;int rows,cols;};
    void run(sycl::queue& q,std::initializer_list<Op> group){
        // DPAS reads one 8x16 half tile in a single subgroup block load.
        const auto x=group.begin()->x;const int cols=group.begin()->cols;
        if(cols>19968)throw std::invalid_argument("XMX activation limit");
        auto dst=packed;
        q.parallel_for(sycl::range<1>(32*cols),[=](sycl::id<1> id){
            int i=id[0];dst[i]=sycl::half(x[((i/16)%32)*cols+(i/512)*16+i%16]);
        });
        auto& list=lists[group.begin()->w]; // fixed mapping per model, unique first weight
        if(!list){
            ze_command_list_desc_t d{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};d.commandQueueGroupOrdinal=ordinal;
            check(zeCommandListCreate(ctx,dev,&d,&list));
            for(auto op:group){
                if(op.x!=x || op.cols!=cols || op.rows%32 || op.cols%64)throw std::invalid_argument("bad XMX shape");
                unsigned i=0;auto arg=[&](auto a){check(zeKernelSetArgumentValue(kernel,i++,sizeof(a),&a));};
                arg(op.w);arg(packed);arg(op.y);arg(op.rows);arg(op.cols);
                ze_group_count_t groups{unsigned(op.rows/8),1,1};
                check(zeCommandListAppendLaunchKernel(list,kernel,&groups,nullptr,0,nullptr));
            }
            check(zeCommandListClose(list));
        }
        q.wait_and_throw();
        check(zeCommandQueueExecuteCommandLists(cq,1,&list,nullptr));
        check(zeCommandQueueSynchronize(cq,UINT64_MAX));
    }
    // All bindings are invariant for the model lifetime. The only changing
    // inputs are the pinned tile and control block; the completion fence owns both.
    template<class Model> int replay(Model& m,int pos,int valid,int rows,bool predict,int* verify){
        const bool native=m.native;
        const int heads=verify?rows:1;
        if(!native)rows=32;
        if(valid<1 || valid>rows || rows>128 || pos<0 || pos>m.layers[3].capacity-valid)
            throw std::invalid_argument("tile outside context");
        if(!hostInput){
            if(native && std::getenv("AILA_MUSE_TRACE")){
                ze_device_properties_t props{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2};
                check(zeDeviceGetProperties(dev,&props));
                if(!props.timerResolution || !props.timestampValidBits)throw std::runtime_error("invalid GPU timer");
                tickNs=1.e9/props.timerResolution;
                stampMask=props.timestampValidBits>=64?UINT64_MAX:(uint64_t(1)<<props.timestampValidBits)-1;
                stamps=sycl::malloc_host<uint64_t>(headStamp+1,*owner);
                if(!stamps)throw std::bad_alloc();
            }
            result=sycl::malloc_device<int>(16,*owner);
            hostResult=sycl::malloc_host<int>(16,*owner);
            if(!result || !hostResult)throw std::bad_alloc();
            hostInput=sycl::malloc_host<float>(tileElements,*owner);
            hostControl=sycl::malloc_host<int>(2,*owner);
            control=sycl::malloc_device<int>(2,*owner);
            freq=sycl::malloc_device<float>(64,*owner);
            if(!hostInput || !hostControl || !control || !freq)throw std::bad_alloc();
            float f[64];for(int d=0;d<64;++d)f[d]=1.f/std::pow(500000.f,float(d)/64.f);
            owner->memcpy(freq,f,sizeof f).wait_and_throw();
            ze_fence_desc_t fd{ZE_STRUCTURE_TYPE_FENCE_DESC};check(zeFenceCreate(cq,&fd,&fence));
        }
        auto begin=[&](int key){
            auto& list=graphs[key];
            if(list)return false;
            ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};desc.commandQueueGroupOrdinal=ordinal;
            check(zeCommandListCreate(ctx,dev,&desc,&list));tile=list;return true;
        };
        auto mv=[&](const Block* w,float* in,float* out,int n,int k,int batch){
            std::string name="glimmer_mv"+std::to_string(batch);
            launch(name.c_str(),128,n/8,w,in,out,n,k);
        };
        if(begin(rows)){
            mark(0);
            check(zeCommandListAppendMemoryCopy(tile,control,hostControl,2*sizeof(int),nullptr,0,nullptr));
            check(zeCommandListAppendMemoryCopy(tile,m.x,hostInput,rows*6656*sizeof(float),nullptr,0,nullptr));
            barrier();
            mark(1);
            auto norm=[&](float* x,const float* w,float* y,int residual){
                launch("muse_norm",256,rows,x,w,y,residual?1.e-8f:1.e-5f,residual);barrier();
            };
            float* input=nullptr;
            auto pack=[&](float* x,int cols){
                input=x;
                if(rows>=32){launch(native?"glimmer_pack":"muse_pack",128,rows*cols/128,x,packed,cols);barrier();}
            };
            auto proj=[&](const Block* w,float* y,int n,int k){
                if(!native)launch("muse_pp",64,n/8,w,packed,y,n,k);
                else if(rows<32)mv(w,input,y,n,k,rows);
                else launch("glimmer_strip",8*m.split,n/8*(rows/32),w,packed,y,n,k,rows/32);
            };
            for(size_t i=0;i<m.layers.size();++i){
                const auto& l=m.layers[i];int ring=i%4==3?0:l.capacity+m.guard;
                norm(m.x,l.input,m.z,0);pack(m.z,6656);
                proj(l.q,m.query,4096,6656);proj(l.k,m.key,256,6656);
                proj(l.v,m.value,256,6656);proj(l.g,m.gate,4096,6656);barrier();
                mark(2+4*i);
                launch("muse_qk",64,rows*34,m.query,m.key,m.value,l.kc,l.vc,control,freq,ring);barrier();
                const bool grouped=native && rows>=32;
                launch(grouped?"glimmer_att4":"muse_att",128,rows*(grouped?8:32),m.query,l.kc,l.vc,m.gate,m.attentionOut,control,ring);barrier();
                mark(3+4*i);
                pack(m.attentionOut,4096);proj(l.o,m.tmp,6656,4096);barrier();
                norm(m.tmp,l.post,m.x,1);norm(m.x,l.preFF,m.z,0);
                mark(4+4*i);
                pack(m.z,6656);proj(l.gate,m.a,19968,6656);proj(l.up,m.b,19968,6656);barrier();
                launch("muse_silu",128,rows*19968/128,m.a,m.b);barrier();
                pack(m.a,19968);proj(l.down,m.tmp,6656,19968);barrier();norm(m.tmp,l.postFF,m.x,1);
                mark(5+4*i);
            }
            check(zeCommandListClose(tile));
        }
        // Chain the output projection only on the final prefill tile or a
        // decode/verification round. Body and head share a single submission.
        List submit[2]={graphs.at(rows),nullptr};
        if(native && predict){
            if(begin(-heads)){
                barrier();
                launch("glimmer_final",256,heads,m.x,m.finalNorm,m.z,control,int(verify!=nullptr));barrier();
                mv(m.head,m.z,m.logits,202048,6656,heads);barrier();
                launch("glimmer_top",256,790*heads,m.logits,m.argScratch,result,0);barrier();
                launch("glimmer_top",256,heads,m.logits,m.argScratch,result,1);barrier();
                check(zeCommandListAppendMemoryCopy(tile,hostResult,result,heads*sizeof(int),nullptr,0,nullptr));
                mark(headStamp);
                check(zeCommandListClose(tile));
            }
            submit[1]=graphs.at(-heads);
        }
        std::copy_n(m.embedding.data(),rows*6656,hostInput);hostControl[0]=pos;hostControl[1]=valid;
        auto start=std::chrono::steady_clock::now();
        check(zeCommandQueueExecuteCommandLists(cq,submit[1]?2:1,submit,fence));
        check(zeFenceHostSynchronize(fence,UINT64_MAX));check(zeFenceReset(fence));
        if(stamps)report(rows,valid,pos,predict,std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());
        if(!native || !predict)return -1;
        for(int i=0;i<heads;i++){
            if(hostResult[i]<0 || hostResult[i]>=202048)throw std::runtime_error("nonfinite native logits");
            if(verify)verify[i]=hostResult[i];
        }
        return hostResult[0];
    }
};
}