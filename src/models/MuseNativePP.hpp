#pragma once
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#include <filesystem>
#include <fstream>
#include <map>
namespace muse {
// One in-order producer and one dedicated Level Zero queue. Lists contain
// fixed USM addresses, never a prompt length or KV position.
class NativePP {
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
public:
    NativePP()=default;
    NativePP(const NativePP&)=delete;
    ~NativePP(){
        if(cq)zeCommandQueueSynchronize(cq,UINT64_MAX);
        for(auto [_,l]:lists)if(l)zeCommandListDestroy(l);
        if(kernel)zeKernelDestroy(kernel);
        if(mod)zeModuleDestroy(mod);
        if(cq)zeCommandQueueDestroy(cq);
        if(packed){owner->wait();sycl::free(packed,*owner);}
    }
    void init(sycl::queue& q){
        constexpr auto backend=sycl::backend::ext_oneapi_level_zero;
        ctx=sycl::get_native<backend>(q.get_context());dev=sycl::get_native<backend>(q.get_device());
        owner=&q;packed=sycl::malloc_device<sycl::half>(32*19968,q);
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
        ze_command_queue_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};desc.ordinal=ordinal;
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
};
}