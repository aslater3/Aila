#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
// DG2 SIMD8 XMX, 32 prompt rows per output tile.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void muse_pp(__global const uchar *w,__global const uint *x,__global float *y,int rows,int cols){
 int lane=get_sub_group_local_id(),sg=get_sub_group_id();
 int n=get_group_id(0)*8+lane;
 __local float partial[8][32][8];
 float8 acc[4]={0};
 for(int k=sg*64;k<cols;k+=512){
  __global const uchar *p=w+((size_t)n*(cols/64)+k/64)*36;
  half2 sz=vload2(0,(__global const half*)(p+32));
  #pragma unroll 1
  for(int j=0;j<64;j+=16){
   uchar16 c=vload16(0,p+(j&31));
   half16 v=fma(convert_half16(j<32?c&(uchar)15:c>>(uchar)4),(half16)sz.x,(half16)sz.y);
   #pragma unroll
   for(int t=0;t<4;t++){
    int8 a=as_int8(intel_sub_group_block_read8(x+(k+j)*16+t*64));
    acc[t]=intel_sub_group_f16_f16_matrix_mad_k16(a,as_int8(v),acc[t]);
   }
  }
 }
 #pragma unroll
 for(int t=0;t<4;t++){
  #pragma unroll
  for(int i=0;i<8;i++)partial[sg][8*t+i][lane]=acc[t][i];
 }
 barrier(CLK_LOCAL_MEM_FENCE);
 for(int t=sg;t<32;t+=8){
  float s=0;
  for(int i=0;i<8;i++)s+=partial[i][t][lane];
  y[t*rows+n]=s;
 }
}