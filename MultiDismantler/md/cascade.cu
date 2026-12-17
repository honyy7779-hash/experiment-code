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

__global__ void refine(const byte_t *edges, const byte_t *alive, byte_t *out,
                       int *labels, int *rank, int n) {
    extern __shared__ int data[];
    int *group = data, *parent = data + n;
    __shared__ int largest;
    int b = blockIdx.x, lane = threadIdx.x, stride = blockDim.x;
    int nn = n*n;
    edges += (size_t)b*2*nn;
    out += (size_t)b*2*nn;
    alive += b*n;
    labels += b*n;
    if (!lane) largest = 0;
    for (int i=lane; i<n; i+=stride) group[i] = alive[i] ? 0 : -1;

    for (int round=0; ; ++round) {
        for (int i=lane; i<n; i+=stride) parent[i] = i;
        __syncthreads();
        const byte_t *a = edges + (round & 1)*nn;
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
        labels[i] = group[i];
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
        bool keep = group[i]>=0 && group[i]==group[j];
        out[k] = keep && edges[k];
        out[nn+k] = keep && edges[nn+k];
    }
    __syncthreads();
    if (!lane) rank[b] = largest;
}

extern "C" int cascade(const byte_t *a, const byte_t *alive, byte_t *out,
                       int *labels, int *rank, int batch, int n, cudaStream_t stream) {
    refine<<<batch, n<=64 ? 128 : 256, 2*n*sizeof(int), stream>>>(a,alive,out,labels,rank,n);
    return cudaGetLastError();
}

// The inference path for large sparse graphs uses one cooperative grid for
// the whole disjoint batch. u and v are global vertex IDs (batch*n + local).
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__global__ void refine_sparse(const int *pairs, const byte_t *alive, int *group,
                              int *scratch, int *rank, float *deg, int b, int n, int m) {
    auto grid = cg::this_grid();
    const int tid = grid.thread_rank(), stride = grid.size(), total = b*n;
    int *changed = scratch+total;
    for (int i=tid; i<total; i+=stride) {
        if (!alive[i]) group[i] = -1;
        deg[2*i] = deg[2*i+1] = 0;
    }
    for (int i=tid; i<b; i+=stride) rank[i] = 0;
    for (int pass=0; ; ++pass) {
        for (int i=tid; i<total; i+=stride) scratch[i] = i;
        if (tid==0) changed[pass&1] = 0;
        grid.sync();
        for (int j=tid; j<m; j+=stride) {
            if (pairs[j] != (pass&1)) continue;
            int u = pairs[j+m], v = pairs[j+2*m];
            if (group[u]>=0 && group[u]==group[v]) unite(scratch,u,v);
        }
        grid.sync();
        bool split = false;
        for (int i=tid; i<total; i+=stride) {
            if (group[i]<0) continue;
            int p=i;
            while (scratch[p]!=p) p=scratch[p];
            split |= group[i]!=p;
            group[i]=p;
        }
        if (split) atomicExch(changed+(pass&1),1);
        grid.sync();
        // Double buffering protects slow readers from next-pass reset.
        if (pass && !changed[pass&1]) break;
    }
    for (int i=tid; i<total; i+=stride) scratch[i] = 0;
    grid.sync();
    for (int i=tid; i<total; i+=stride)
        if (group[i]>=0) atomicAdd(scratch+group[i],1);
    for (int j=tid; j<m; j+=stride) {
        int u=pairs[j+m], v=pairs[j+2*m];
        if (group[u]>=0 && group[u]==group[v]) {
            int offset = (u/n + pairs[j])*n;
            atomicAdd(deg + offset + u, 1.f);
            atomicAdd(deg + offset + v, 1.f);
        }
    }
    grid.sync();
    for (int i=tid; i<total; i+=stride)
        if (scratch[i]) atomicMax(rank+i/n, scratch[i]);
}

extern "C" int sparse(const int *pairs, const byte_t *alive, int *group, int *scratch,
                      int *rank, float *deg, int b, int n, int m, cudaStream_t stream) {
    void *args[] = {&pairs,&alive,&group,&scratch,&rank,&deg,&b,&n,&m};
    int device, sms, active;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,refine_sparse,256,0);
    int blocks = min(sms*min(2,active),max(1,(max(b*n,m)+255)/256));
    return cudaLaunchCooperativeKernel((void*)refine_sparse, blocks, 256, args, 0, stream);
}

// SpMM on two undirected CSR layers. The last row is the virtual receiver,
// whose reduction is done separately. Labels mask all cascade-invalid edges.
__global__ void sum_rows(const int *rows, const int *col, const int *group,
                         const float *h, float *out, int n, int d, int width) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if (idx>=width) return;
    int i=idx/d, k=idx%d, layer=i/n, u=i%n;
    int base=layer*(n+1)*d, gbase=(layer/2)*n;
    int label=group[gbase+u];
    float acc=0;
    if (label>=0) {
        for (int j=rows[i]; j<rows[i+1]; ++j) {
            int v=col[j];
            if (group[gbase+v]==label) acc += h[base+v*d+k];
        }
    }
    out[base+u*d+k]=acc;
}

extern "C" int aggregate(const int *rows, const int *col, const int *group,
                         const float *h, float *out, int b, int n, int d, cudaStream_t stream) {
    int size=b*2*n*d;
    sum_rows<<<(size+255)/256,256,0,stream>>>(rows,col,group,h,out,n,d,size);
    return cudaGetLastError();
}
