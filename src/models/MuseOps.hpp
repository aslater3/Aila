#pragma once
#include <sycl/sycl.hpp>

namespace muse {
// Return lowest index of maximum finite logit, or -1 for any NaN/Inf.
// Workspace: ceil(n / 256) + 1 device ints. Synchronous.
int gpu_argmax(sycl::queue&,const float*,int,int*);
// All pointers are queue-accessible USM; queue MUST be in-order. Asynchronous.
// Centered-weight RMSNorm. x == y is supported; n must be positive.
void norm(sycl::queue& queue, const float* x, const float* raw_weight,
          float* y, int n, float eps, int rows=1);
void add(sycl::queue& queue, float* residual, const float* x, int n, float multiplier);
void silu(sycl::queue& queue, float* gate, const float* up, int n);
// Model's final logits: 20*tanh(logit*0.19611613513818404/20).
void output_scale(sycl::queue& queue, float* logits, int n);
// Per row, Muse-Glimmer-1.5: q[32,128], k/v[2,128], out[32,128].
// Mutates q/k: unweighted head RMSNorm (eps=1e-5), q *= 3.87,
// sliding-only split-half RoPE(theta=500000). Full layers have NO RoPE.
// kc/vc[capacity+guard,256] (guard is physical padding, not visible history), scratch >= rows*32*capacity floats.
// Sliding capacity=min(2048,ctx), full capacity=ctx; full requires pos<capacity.
// Cache must contain all preceding live tokens, written sequentially. pos>=0.
// Does NOT apply sigmoid output gate or o_proj. No learned Q/K norm weights.
void attention(sycl::queue& queue, float* q, float* k, float* v,
               sycl::half* kc, sycl::half* vc, float* out, int pos,
               bool sliding, int capacity, float* scratch, int rows=1,int guard=0);
} // namespace muse