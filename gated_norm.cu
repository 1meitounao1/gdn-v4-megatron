// NVRTC, no platform headers required. One warp owns a head of 128 values.
using T = unsigned short;
using I = long long;
__device__ __forceinline__ float fp(T t) {
    return __uint_as_float(unsigned(t)<<16);
}
__device__ __forceinline__ T bf(float f) {
    T t;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(t) : "f"(f));
    return t;
}
__device__ __forceinline__ float sum_warp(float x) {
    #pragma unroll
    for(int offset=16;offset;offset>>=1)
        x+=__shfl_xor_sync(0xffffffffu,x,offset);
    return x;
}
__device__ __forceinline__ I gate_offset(int r,int heads,int length,int sb,int st,int sh) {
    int token=r/heads;
    return I(token/length)*sb+I(token%length)*st+I(r%heads)*sh;
}

#if !BACKWARD
extern "C" __global__ void norm_fwd(
        const T* X,const T* Z,const T* W,T* Y,
        int rows,int heads,int length,int sb,int st,int sh,int eps_bits) {
    int lane=threadIdx.x%32, r=(blockDim.x*blockIdx.x+threadIdx.x)/32;
    if(r>=rows) return;
    I i=I(r)*128+lane, j=gate_offset(r,heads,length,sb,st,sh)+lane;
    float x[4],z[4],ss=0.f;
    #pragma unroll
    for(int k=0;k<4;++k){
        x[k]=fp(X[i+32*k]);
        z[k]=fp(Z[j+32*k]);
        ss+=x[k]*x[k];
    }
    float inv=rsqrtf(sum_warp(ss)/128.f+__int_as_float(eps_bits));
    #pragma unroll
    for(int k=0;k<4;++k){
        float norm=fp(bf(x[k]*inv*fp(W[32*k+lane])));
        Y[i+32*k]=bf(norm*(z[k]/(1.f+expf(-z[k]))));
    }
}
#else
// Recompute the row statistic in registers, accumulate dW over rows per warp.
// A final FP32 reduction of the small partial matrix is done by PyTorch.
extern "C" __global__ void norm_bwd(
        const T* X,const T* Z,const T* W,const T* DY,T* DX,T* DZ,float* DW,
        int rows,int heads,int length,int sb,int st,int sh,int eps_bits) {
    int lane=threadIdx.x%32, wid=(blockDim.x*blockIdx.x+threadIdx.x)/32;
    int warps=gridDim.x*blockDim.x/32;
    float dw[4]={}, w[4];
    #pragma unroll
    for(int k=0;k<4;++k) w[k]=fp(W[lane+32*k]);
    for(int r=wid;r<rows;r+=warps){
        I i=I(r)*128+lane, j=gate_offset(r,heads,length,sb,st,sh)+lane;
        float x[4],z[4],dy[4],du[4],ss=0.f,dot=0.f;
        #pragma unroll
        for(int k=0;k<4;++k){
            x[k]=fp(X[i+32*k]);
            z[k]=fp(Z[j+32*k]);
            dy[k]=fp(DY[i+32*k]);
            ss+=x[k]*x[k];
        }
        float inv=rsqrtf(sum_warp(ss)/128.f+__int_as_float(eps_bits));
        #pragma unroll
        for(int k=0;k<4;++k){
            float u=x[k]*inv;
            float sig=1.f/(1.f+expf(-z[k]));
            float norm=fp(bf(u*w[k]));
            DZ[i+32*k]=bf(dy[k]*norm*sig*(1.f+z[k]*(1.f-sig)));
            // RMSNorm returns BF16. Round the gradient at the same boundary.
            float dn=fp(bf(dy[k]*(z[k]*sig)));
            dw[k]+=dn*u;
            du[k]=dn*w[k];
            dot+=du[k]*u;
        }
        dot=sum_warp(dot)/128.f;
        #pragma unroll
        for(int k=0;k<4;++k)
            DX[i+32*k]=bf((du[k]-(x[k]*inv)*dot)*inv);
    }
    #pragma unroll
    for(int k=0;k<4;++k) DW[wid*128+lane+32*k]=dw[k];
}
#endif
