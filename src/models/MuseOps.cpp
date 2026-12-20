#include "MuseOps.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace muse {
int gpu_argmax(sycl::queue& q,const float* logits,int n,int* tmp){
    if(n<1)throw std::invalid_argument("empty logits");
    const int groups=(n+255)/256;
    for(int pass=0;pass<2;pass++){
        q.parallel_for(sycl::nd_range<1>(pass?256:groups*256,256),[=](sycl::nd_item<1> it){
            int lane=it.get_local_linear_id(),best=n,bad=0;
            float mx=-std::numeric_limits<float>::max();
            for(int j=pass?lane:int(it.get_global_linear_id());j<(pass?groups:n);j+=pass?256:n){
                int i=pass?tmp[j]:j;
                if(i<0){bad=1;continue;}
                float x=logits[i];
                if((sycl::bit_cast<unsigned>(x)&0x7f800000u)==0x7f800000u){bad=1;continue;}
                if(x>mx || (x==mx && i<best)){mx=x;best=i;}
            }
            auto g=it.get_group();
            float top=sycl::reduce_over_group(g,mx,sycl::maximum<float>());
            int id=sycl::reduce_over_group(g,bad?-1:(mx==top?best:n),sycl::minimum<int>());
            if(!lane)tmp[pass?groups:it.get_group_linear_id()]=id;
        });
    }
    int id;q.memcpy(&id,tmp+groups,sizeof(id)).wait_and_throw();return id;
}
void norm(sycl::queue& queue, const float* x, const float* raw_weight,
          float* y, int n, float eps, int rows) {
    if (n <= 0 || rows<1) throw std::invalid_argument("Muse norm requires n>0");
    queue.parallel_for(sycl::nd_range<1>(256*rows, 256), [=](sycl::nd_item<1> it) {
        int off=it.get_group_linear_id()*n;
        const int lane = it.get_local_linear_id();
        float sum = 0;
        for (int i = lane; i < n; i += 256) sum += x[off+i] * x[off+i];
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float inv = sycl::rsqrt(sum / float(n) + eps);
        // Collective above finishes all input reads before in-place writes.
        for (int i = lane; i < n; i += 256)
            y[off+i] = x[off+i] * inv * (1.0f + raw_weight[i]);
    });
}
void add(sycl::queue& queue, float* residual, const float* x, int n, float multiplier) {
    if (n <= 0) return;
    queue.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        residual[i] += x[i] * multiplier;
    });
}
void silu(sycl::queue& queue, float* gate, const float* up, int n) {
    if (n <= 0) return;
    queue.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const float g = gate[i];
        gate[i] = g / (1.0f + sycl::exp(-g)) * up[i];
    });
}
void output_scale(sycl::queue& queue, float* logits, int n) {
    if (n <= 0) return;
    queue.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        logits[i] = 20.0f * sycl::tanh(logits[i] * (0.19611613513818404f / 20.0f));
    });
}
void attention(sycl::queue& queue, float* q, float* k, float* v,
               sycl::half* kc, sycl::half* vc, float* out, int pos,
               bool sliding, int capacity, float* scratch, int rows, int guard) {
    if(guard<0 || guard>32 || (!sliding && guard))throw std::invalid_argument("bad KV guard");
    const int physical=capacity+guard;
    if(rows<1 || rows>32 || (rows>1 && pos>capacity-rows && (!sliding || guard<rows)))throw std::invalid_argument("batch crosses ring boundary");
    if (pos < 0 || capacity <= 0 || (!sliding && pos >= capacity) ||
        (sliding && capacity > 2048))
        throw std::invalid_argument("Invalid Muse attention position/cache capacity");
    const int width = std::min(pos + rows, capacity);
    // Cache host-computed float frequencies: device pow approximation errors
    // become visible phase errors at long positions. No device allocation.
    static const std::array<float, 64> frequencies = [] {
        std::array<float, 64> a{};
        for (int d = 0; d < 64; ++d)
            a[d] = 1.0f / std::pow(500000.0f, float(d) / 64.0f);
        return a;
    }();
    const auto inv_freq = frequencies;
    // One group per Q/K head. Each lane owns a split-half rotary pair,
    // eliminating in-place RoPE read/write races.
    queue.parallel_for(sycl::nd_range<1>(rows * 34 * 64, 64), [=](sycl::nd_item<1> it) {
        const int h = it.get_group_linear_id()%34;
        const int r = it.get_group_linear_id()/34;
        const int d = it.get_local_linear_id();
        float* x = h < 32 ? q + r*4096 + h * 128 : k + r*256 + (h - 32) * 128;
        const float a = x[d], b = x[d + 64];
        float sum = sycl::reduce_over_group(it.get_group(), a*a + b*b, sycl::plus<float>());
        const float scale = sycl::rsqrt(sum / 128.0f + 1e-5f) * (h < 32 ? 3.87f : 1.0f);
        float aa = a * scale, bb = b * scale;
        if (sliding) {
            const float angle = float(pos+r) * inv_freq[d];
            const float c = sycl::cos(angle), s = sycl::sin(angle);
            const float rotated = aa*c - bb*s;
            bb = bb*c + aa*s;
            aa = rotated;
        }
        x[d] = aa;
        x[d + 64] = bb;
    });

    queue.parallel_for(sycl::range<1>(256*rows), [=](sycl::id<1> id) {
        const int d = id[0];
        const int dst=((pos+d/256)%physical)*256+d%256;
        kc[dst] = sycl::half(k[d]);
        vc[dst] = sycl::half(v[d]);
    });
    queue.parallel_for(sycl::nd_range<1>(size_t(32)*width*rows*128, 128), [=](sycl::nd_item<1> it) {
        const int pair = it.get_group_linear_id();
        const int r=pair/(32*width), h=(pair/width)%32, t=pair%width;
        const int first=std::max(0,pos+r+1-capacity);
        if(t>pos+r)return;
        const int d = it.get_local_linear_id();
        const int token = sliding ? (first + t) % physical : t;
        const float dot = q[r*4096+h*128+d] * float(kc[token*256+(h/16)*128+d]);
        const float sum = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
        if (d == 0) scratch[(r*32+h)*width+t] = sum * 0.08838834764831845f;
    });
    queue.parallel_for(sycl::nd_range<1>(rows*32*256, 256), [=](sycl::nd_item<1> it) {
        const int r=it.get_group_linear_id()/32, count=std::min(pos+r+1,capacity);
        const int h = it.get_group_linear_id()%32, lane = it.get_local_linear_id();
        float maxval = -std::numeric_limits<float>::infinity();
        for (int t=lane; t<count; t+=256) maxval = sycl::fmax(maxval, scratch[(r*32+h)*width+t]);
        maxval = sycl::reduce_over_group(it.get_group(), maxval, sycl::maximum<float>());
        float total = 0;
        for (int t=lane; t<count; t+=256) {
            const float p = sycl::exp(scratch[(r*32+h)*width+t] - maxval);
            scratch[(r*32+h)*width+t] = p;
            total += p;
        }
        total = sycl::reduce_over_group(it.get_group(), total, sycl::plus<float>());
        for (int t=lane; t<count; t+=256) scratch[(r*32+h)*width+t] /= total;
    });
    queue.parallel_for(sycl::range<1>(rows*4096), [=](sycl::id<1> id) {
        const int r=id[0]/4096, count=std::min(pos+r+1,capacity),first=pos+r+1-count;
        const int h = (id[0]/128)%32, d = id[0]%128;
        float sum = 0;
        for (int t=0; t<count; ++t) {
            const int token = sliding ? (first+t)%physical : t;
            sum += scratch[(r*32+h)*width+t] * float(vc[token*256+(h/16)*128+d]);
        }
        out[id] = sum;
    });
}
} // namespace muse
