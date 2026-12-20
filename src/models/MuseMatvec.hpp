#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
namespace muse {
struct Block { uint8_t codes[32]; sycl::half scale,bias; };
static_assert(sizeof(Block)==36);
// One subgroup per row. Neighbouring lanes read adjacent weights and activations.
template<int Batch=1,bool Fused=false> inline sycl::event project(sycl::queue& queue,const Block* weights,const float* x,float* y,int rows,int cols,
        const Block* kWeights=nullptr,const Block* vWeights=nullptr,const Block* gWeights=nullptr,
        float* keys=nullptr,float* values=nullptr,float* gates=nullptr) {
    if (cols%64 || rows%8) throw std::invalid_argument("bad Q4 projection dimensions");
    const int total=Fused?2*rows+512:rows;
    if(Fused && (!kWeights || !vWeights || !gWeights || !keys || !values || !gates))throw std::invalid_argument("incomplete QKVG");
    return queue.parallel_for(sycl::nd_range<1>(size_t(total)*16,128),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg=it.get_sub_group();
        int row=it.get_global_linear_id()/16, lane=sg.get_local_linear_id();
        const Block* base=weights;
        float* dst=y;int stride=rows;
        // Run the small K/V matrices in the same launch as Q and the attention gate.
        // This fills otherwise idle subgroups without changing accumulation order.
        if constexpr(Fused) if(row>=rows) {
            row-=rows;
            if(row<rows){base=gWeights;dst=gates;}
            else {
                row-=rows;stride=256;
                if(row<256){base=kWeights;dst=keys;}
                else {row-=256;base=vWeights;dst=values;}
            }
        }
        const Block* w=base+row*(cols/64);
        float sums[Batch]={};
        for(int i=0;i<cols/64;i++) {
            float s=float(w[i].scale),z=float(w[i].bias);
            #pragma unroll
            for(int j=0;j<32;j+=16) {
                int a=lane+j, k=i*64+a;
                unsigned code=w[i].codes[a];
                float lo=sycl::fma(float(code&15),s,z),hi=sycl::fma(float(code>>4),s,z);
                #pragma unroll
                for(int t=0;t<Batch;t++){
                    sums[t]=sycl::fma(x[t*cols+k],lo,sums[t]);
                    sums[t]=sycl::fma(x[t*cols+k+32],hi,sums[t]);
                }
            }
        }
        #pragma unroll
        for(int t=0;t<Batch;t++){
            float sum=sycl::reduce_over_group(sg,sums[t],sycl::plus<float>());
            if(!lane)dst[t*stride+row]=sum;
        }
    });
}

// Each half subgroup reads one contiguous affine block. Two independent
// accumulators avoid serializing the two halves of each byte.
inline sycl::event project_pair(sycl::queue& queue,const Block* weights,
                                const float* x,float* y,int rows,int cols){
    if(cols%128 || rows%8)throw std::invalid_argument("bad paired Q4 shape");
    return queue.parallel_for(sycl::nd_range<1>(size_t(rows)*16,128),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg=it.get_sub_group();
        int row=it.get_global_linear_id()/16,lane=sg.get_local_linear_id();
        const Block* w=weights+row*(cols/64);
        float lo=0,hi=0;
        for(int i=lane/8;i<cols/64;i+=2){
            int j=(lane%8)*4;
            float scale=w[i].scale,bias=w[i].bias;
            unsigned bits;
            __builtin_memcpy(&bits,w[i].codes+j,4);
            const float* in=x+i*64+j;
            #pragma unroll
            for(int b=0;b<4;b++){
                unsigned c=bits>>(8*b);
                lo=sycl::fma(in[b],sycl::fma(float(c&15),scale,bias),lo);
                hi=sycl::fma(in[b+32],sycl::fma(float((c>>4)&15),scale,bias),hi);
            }
        }
        float total=sycl::reduce_over_group(sg,lo+hi,sycl::plus<float>());
        if(!lane)y[row]=total;
    });
}
}
