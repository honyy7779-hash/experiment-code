// CSR evaluation. Real devices stay in both layers until one degree vanishes.
#include <cuda_runtime.h>
using byte_t = unsigned char;

__global__ void peel_rows(const int *row, const int *col, const float *values,
                          byte_t *live, float *degrees, float *strength, int n) {
    extern __shared__ byte_t survives[];
    int g = blockIdx.x;
    live += g*n;
    for (;;) {
        for (int i=threadIdx.x; i<n; i+=blockDim.x) {
            bool valid = live[i];
            for (int l=0; l<2; ++l) {
                int r = (2*g+l)*n+i, count = 0;
                float sum = 0;
                if (live[i]) {
                    for (int p=row[r]; p<row[r+1]; ++p) {
                        if (live[col[p]]) {
                            ++count;
                            sum += values[p];
                        }
                    }
                }
                degrees[r] = count;
                strength[r] = sum;
                valid &= count > 0;
            }
            survives[i] = valid;
        }
        __syncthreads();
        bool lost = false;
        for (int i=threadIdx.x; i<n; i+=blockDim.x) {
            lost |= live[i] && !survives[i];
            live[i] = survives[i];
        }
        if (!__syncthreads_or(lost)) break;
    }
}

extern "C" int peel(const int *row, const int *col, const float *values,
                    byte_t *live, float *degrees, float *strength, int b, int n, cudaStream_t stream) {
    peel_rows<<<b,256,n,stream>>>(row,col,values,live,degrees,strength,n);
    return cudaGetLastError();
}

__global__ void weighted_rows(const int *row, const int *col, const float *values,
                              const byte_t *live, const float *h, float *out,
                              int n, int d, int width) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if (idx>=width) return;
    int r=idx/d, k=idx%d, layer=r/n, u=r%n;
    int base=layer*(n+1)*d;
    live += (layer/2)*n;
    float sum=0;
    if (live[u]) {
        for (int p=row[r]; p<row[r+1]; ++p) {
            int v=col[p];
            if (live[v]) sum += values[p]*h[base+v*d+k];
        }
    }
    out[base+u*d+k]=sum;
}

extern "C" int aggregate(const int *row, const int *col, const float *values,
                         const byte_t *live, const float *h, float *out,
                         int b, int n, int d, cudaStream_t stream) {
    int count=b*2*n*d;
    weighted_rows<<<(count+255)/256,256,0,stream>>>(row,col,values,live,h,out,n,d,count);
    return cudaGetLastError();
}
