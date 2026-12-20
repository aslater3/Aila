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
// Glimmer-specific tile ABI. ctrl = {absolute start, number of real rows}.
__kernel void muse_pack(__global const float *x, __global half *dst, int cols){
    int i=get_global_id(0);
    dst[i]=convert_half_rte(x[((i/16)%32)*cols+(i/512)*16+i%16]);
}
__kernel void muse_norm(__global const float *x,__global const float *w,
                        __global float *y,float eps,int residual){
    int r=get_group_id(0),d=get_local_id(0),off=r*6656;
    float s=0;
    for(int i=d;i<6656;i+=256)s+=x[off+i]*x[off+i];
    float inv=rsqrt(work_group_reduce_add(s)/6656.f+eps);
    for(int i=d;i<6656;i+=256){
        float v=x[off+i]*inv*(1.f+w[i]);
        y[off+i]=residual?y[off+i]+v:v;
    }
}
__kernel void muse_silu(__global float *a,__global const float *b){
    int i=get_global_id(0);float g=a[i];a[i]=g/(1.f+exp(-g))*b[i];
}
__kernel void muse_qk(__global float *q,__global float *k,__global const float *v,
                      __global half *kc,__global half *vc,__global const int *ctrl,
                      __global const float *freq,int ring){
    int r=get_group_id(0)/34,h=get_group_id(0)%34,d=get_local_id(0);
    if(r>=ctrl[1])return;
    int p=ctrl[0]+r;
    __global float *z=h<32?q+r*4096+h*128:k+r*256+(h-32)*128;
    float a=z[d],b=z[d+64];
    float g=rsqrt(work_group_reduce_add(a*a+b*b)/128.f+1.e-5f)*(h<32?3.87f:1.f);
    a*=g;b*=g;
    if(ring){
        float angle=p*freq[d],c=cos(angle),s=sin(angle);
        float t=a*c-b*s;b=b*c+a*s;a=t;
    }
    if(h<32){z[d]=a;z[d+64]=b;}
    else {
        int j=(h-32)*128+d,slot=(ring?p%ring:p)*256+j;
        kc[slot]=convert_half_rte(a);kc[slot+64]=convert_half_rte(b);
        vc[slot]=convert_half_rte(v[r*256+j]);vc[slot+64]=convert_half_rte(v[r*256+j+64]);
    }
}
// One group per query head. Stream 128 keys at a time and merge softmax
// normalizers with a running max. No context-sized score readback or scratch.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void muse_att(__global const float *q,__global const half *kc,__global const half *vc,
                       __global const float *gate,__global float *out,__global const int *ctrl,int ring){
    int head=get_group_id(0),r=head/32,d=get_local_id(0),kv=((head%32)/16)*128;
    int index=head*128+d;
    if(r>=ctrl[1]){out[index]=0;return;}
    int p=ctrl[0]+r,start=ring?max(0,p-2047):0;
    __local float prob[128];
    int lane=get_sub_group_local_id();
    float8 query=vload8(lane,q+head*128);
    float m=-INFINITY,sum=0,acc=0;
    for(int base=start;base<=p;base+=128){
        int count=min(128,p-base+1);
        for(int t=get_sub_group_id();t<count;t+=8){
            int key=ring?(base+t)%ring:base+t;
            float8 a=query*convert_float8(vload8(lane,kc+key*256+kv));
            float4 b=a.lo+a.hi;
            float s=sub_group_reduce_add((b.x+b.y)+(b.z+b.w));
            if(!lane)prob[t]=s*0.08838834764831845f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float score=d<count?prob[d]:-INFINITY;
        float next=fmax(m,work_group_reduce_max(score));
        float scale=exp(m-next),weight=exp(score-next);
        prob[d]=weight;
        sum=sum*scale+work_group_reduce_add(weight);acc*=scale;m=next;
        barrier(CLK_LOCAL_MEM_FENCE);
        for(int t=0;t<count;t++){
            int key=ring?(base+t)%ring:base+t;
            acc+=prob[t]*convert_float(vc[key*256+kv+d]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    out[index]=(acc/sum)/(1.f+exp(-gate[index]));
}
// All graph matrices use 8 output channels per stripe, then K block,
// then channel within stripe. Each block retains the original 36 bytes.
// Map adjacent workgroups to the same weights across 32-row subtiles.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void glimmer_strip(__global const uchar *w,__global const uint *x,
                            __global float *y,int rows,int cols,int strips){
    int lane=get_sub_group_local_id(),sg=get_sub_group_id();
    int tile=get_group_id(0)%strips,n=get_group_id(0)/strips*8+lane;
    int split=get_local_size(0)/8;
    x+=tile*16*cols;y+=tile*32*rows;
    __local float partial[8][32][8];
    float8 acc[4]={0};
    for(int k=sg*64;k<cols;k+=64*split){
        __global const uint *p=(__global const uint*)w+((n/8*(cols/64)+k/64)*8+lane)*9;
        half2 sz=as_half2(p[8]);
        #pragma unroll 1
        for(int j=0;j<32;j+=16){
            uchar16 c=as_uchar16(vload4(j/16,p));
            #pragma unroll 1
            for(int h=0;h<2;h++){
                half16 v=fma(convert_half16(h?c>>(uchar)4:c&(uchar)15),(half16)sz.x,(half16)sz.y);
                #pragma unroll
                for(int t=0;t<4;t++){
                    int8 a=as_int8(intel_sub_group_block_read8(x+(k+j+h*32)*16+t*64));
                    acc[t]=intel_sub_group_f16_f16_matrix_mad_k16(a,as_int8(v),acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for(int t=0;t<4;t++){
        #pragma unroll
        for(int i=0;i<8;i++)partial[sg][8*t+i][lane]=acc[t][i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for(int t=sg;t<32;t+=split){
        float s=0;for(int i=0;i<split;i++)s+=partial[i][t][lane];
        y[t*rows+n]=s;
    }
}

// Same FP32 accumulation and subgroup shape at every verifier width.
#define GLIMMER_MV(batch) \
__attribute__((intel_reqd_sub_group_size(16))) \
__kernel void glimmer_mv##batch(__global const uchar *w,__global const float *x, \
                         __global float *y,int rows,int cols){ \
    int lane=get_sub_group_local_id(),n=get_global_id(0)/16; \
    float lo[batch]={0},hi[batch]={0}; \
    for(int i=lane/8;i<cols/64;i+=2){ \
        int j=(lane%8)*4; \
        __global const uint *p=(__global const uint*)w+((n/8*(cols/64)+i)*8+n%8)*9; \
        float2 sb=convert_float2(as_half2(p[8]));uint code=p[j/4]; \
        uchar4 c=as_uchar4(code); \
        float4 l=fma(convert_float4(c&(uchar)15),(float4)sb.x,(float4)sb.y); \
        float4 u=fma(convert_float4(c>>(uchar)4),(float4)sb.x,(float4)sb.y); \
        _Pragma("unroll") \
        for(int r=0;r<batch;r++){ \
            int k=r*cols+i*64+j; \
            float4 a=vload4(0,x+k),b=vload4(0,x+k+32); \
            lo[r]=fma(a.w,l.w,fma(a.z,l.z,fma(a.y,l.y,fma(a.x,l.x,lo[r])))); \
            hi[r]=fma(b.w,u.w,fma(b.z,u.z,fma(b.y,u.y,fma(b.x,u.x,hi[r])))); \
        } \
    } \
    for(int r=0;r<batch;r++){ \
        float s=sub_group_reduce_add(lo[r]+hi[r]);if(!lane)y[r*rows+n]=s; \
    } \
}
GLIMMER_MV(1)
GLIMMER_MV(2)
GLIMMER_MV(4)
GLIMMER_MV(8)
GLIMMER_MV(16)
__kernel void glimmer_pack(__global const float *x,__global half *dst,int cols){
    int i=get_global_id(0),block=i/(32*cols),j=i%(32*cols);
    dst[i]=convert_half_rte(x[(block*32+(j/16)%32)*cols+(j/512)*16+j%16]);
}
__kernel void glimmer_final(__global const float *x,__global const float *w,
                            __global float *y,__global const int *ctrl,int all){
    int r=get_group_id(0),d=get_local_id(0);x+=(all?r:ctrl[1]-1)*6656;
    float s=0;for(int j=d;j<6656;j+=256)s+=x[j]*x[j];
    float inv=rsqrt(work_group_reduce_add(s)/6656.f+1.e-5f);
    for(int j=d;j<6656;j+=256)y[r*6656+j]=x[j]*inv*w[j];
}
// Fold non-finite detection into the index: -1 wins every comparison.
__kernel void glimmer_top(__global const float *logits,__global int *tmp,
                          __global int *result,int pass){
    int g=get_group_id(0),r=pass?g:g/790,d=get_local_id(0),id=202048,bad=0;
    float mx=-FLT_MAX;
    for(int j=pass?d:(g%790)*256+d;j<(pass?790:202048);j+=pass?256:202048){
        int i=pass?tmp[r*790+j]:j;
        if(i<0){bad=1;continue;}
        float f=logits[r*202048+i];
        if(!isfinite(f)){bad=1;continue;}
        if(f>mx || (f==mx && i<id)){mx=f;id=i;}
    }
    float best=work_group_reduce_max(mx);
    int top=work_group_reduce_min(bad?-1:(mx==best?id:202048));
    if(!d){if(pass)result[r]=top;else tmp[g]=top;}
}
// Four query heads per workgroup: each K and V fragment is shared across
// four queries of one KV head, with independent online softmax statistics.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void glimmer_att4(__global const float *q,__global const half *kc,__global const half *vc,
                          __global const float *gate,__global float *out,__global const int *ctrl,int ring){
    int head=get_group_id(0)*4,r=head/32,d=get_local_id(0),kv=((head%32)/16)*128;
    if(r>=ctrl[1]){
        for(int h=0;h<4;h++)out[(head+h)*128+d]=0;
        return;
    }
    int p=ctrl[0]+r,start=ring?max(0,p-2047):0,lane=get_sub_group_local_id();
    __local float4 prob[128];
    float8 query[4];
    #pragma unroll
    for(int h=0;h<4;h++)query[h]=vload8(lane,q+(head+h)*128);
    float4 m=-INFINITY,sum=0,acc=0;
    for(int base=start;base<=p;base+=128){
        int count=min(128,p-base+1);
        for(int t=get_sub_group_id();t<count;t+=8){
            int key=ring?(base+t)%ring:base+t;
            float8 k=convert_float8(vload8(lane,kc+key*256+kv));
            float4 scores;
            #pragma unroll
            for(int h=0;h<4;h++){
                float8 a=query[h]*k;float4 b=a.lo+a.hi;
                scores[h]=sub_group_reduce_add((b.x+b.y)+(b.z+b.w));
            }
            if(!lane)prob[t]=scores*0.08838834764831845f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float4 score=d<count?prob[d]:(float4)(-INFINITY),next,block;
        #pragma unroll
        for(int h=0;h<4;h++)next[h]=fmax(m[h],work_group_reduce_max(score[h]));
        float4 scale=exp(m-next),weight=exp(score-next);
        #pragma unroll
        for(int h=0;h<4;h++)block[h]=work_group_reduce_add(weight[h]);
        prob[d]=weight;sum=sum*scale+block;acc*=scale;m=next;
        barrier(CLK_LOCAL_MEM_FENCE);
        for(int t=0;t<count;t++){
            int key=ring?(base+t)%ring:base+t;
            acc+=prob[t]*convert_float(vc[key*256+kv+d]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for(int h=0;h<4;h++){
        int i=(head+h)*128+d;out[i]=(acc[h]/sum[h])/(1.f+exp(-gate[i]));
    }
}
