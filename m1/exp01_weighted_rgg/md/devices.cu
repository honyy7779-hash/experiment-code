// One multiplex per block. Partition refinement by alternate connectivity.
// Only roots are linked, always to a smaller index. No host convergence loop.
#include <cuda_runtime.h>
using byte_t = unsigned char;

__device__ int root(int *parent, int v) {
    int p;
    while ((p = atomicAdd(parent + v, 0)) != v) v = p;
    return v;
}

__device__ void unite(int *parent, int i, int j) {
    for (;;) {
        i = root(parent, i);
        j = root(parent, j);
        if (i == j) return;
        int hi = max(i,j);
        if (atomicCAS(parent + hi, hi, min(i,j)) == hi) return;
    }
}

__global__ void refine(const float *edges, byte_t *alive, float *out,
                       int *rank, int n) {
    extern __shared__ int data[];
    int *group = data, *parent = data + n;
    __shared__ int largest;
    int b = blockIdx.x, lane = threadIdx.x, stride = blockDim.x;
    int nn = n*n;
    edges += (size_t)b*2*nn;
    out += (size_t)b*2*nn;
    alive += b*n;
    // Use parent as a buffer so all degrees refer to the same round.
    for (;;) {
        for (int i=lane; i<n; i+=stride) {
            bool c=false, d=false;
            if (alive[i]) {
                for (int j=0; j<n && !(c && d); ++j) {
                    if (alive[j]) {
                        c |= edges[i*n+j] > 0;
                        d |= edges[nn+i*n+j] > 0;
                    }
                }
            }
            parent[i] = c && d;
        }
        __syncthreads();
        bool lost=false;
        for (int i=lane; i<n; i+=stride) {
            lost |= alive[i] && !parent[i];
            alive[i] = parent[i];
        }
        if (!__syncthreads_or(lost)) break;
    }
    // From here on, group labels are used for measurement only.
    if (!lane) largest = 0;
    for (int i=lane; i<n; i+=stride) group[i] = alive[i] ? 0 : -1;

    for (int round=0; ; ++round) {
        for (int i=lane; i<n; i+=stride) parent[i] = i;
        __syncthreads();
        const float *a = edges + (round & 1)*nn;
        for (int k=lane; k<nn; k+=stride) {
            if (!a[k]) continue;
            int i = k/n, j = k%n;
            if (i<j && group[i]>=0 && group[i]==group[j]) unite(parent,i,j);
        }
        __syncthreads();
        bool changed = false;
        for (int i=lane; i<n; i+=stride) {
            if (group[i]<0) continue;
            int p = i;
            while (parent[p]!=p) p = parent[p];
            changed |= group[i]!=p;
            group[i] = p;
        }
        int any = __syncthreads_or(changed);
        if (round && !any) break;
    }
    for (int i=lane; i<n; i+=stride) {
        parent[i] = 0;
    }
    __syncthreads();
    for (int i=lane; i<n; i+=stride)
        if (group[i]>=0) atomicAdd(parent + group[i], 1);
    __syncthreads();
    for (int i=lane; i<n; i+=stride)
        if (parent[i]) atomicMax(&largest,parent[i]);
    for (int k=lane; k<nn; k+=stride) {
        int i = k/n, j = k%n;
        bool keep = alive[i] && alive[j];
        out[k] = keep ? edges[k] : 0.f;
        out[nn+k] = keep ? edges[nn+k] : 0.f;
    }
    __syncthreads();
    if (!lane) rank[b] = largest;
}

extern "C" int devices(const float *a, byte_t *alive, float *out,
                       int *rank, int batch, int n, cudaStream_t stream) {
    refine<<<batch, n<=64 ? 128 : 256, 2*n*sizeof(int), stream>>>(a,alive,out,rank,n);
    return cudaGetLastError();
}

