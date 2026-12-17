// Independent CPU replay. Uses queues for isolation and BFS for both layers.
// No CUDA labels, masks or intermediate states are reused.
#include <algorithm>
#include <vector>
#include <cmath>

struct Duplex {
    int n;
    std::vector<std::vector<int>> adj;
    std::vector<int> degree, live, todo, block, next, queue;
    Duplex(int n): n(n), adj(2*n), degree(2*n), live(n,1), block(n), next(n), queue(n) {}
    void connect(int l, int i, int j) {
        adj[l*n+i].push_back(j);
        adj[l*n+j].push_back(i);
        ++degree[l*n+i]; ++degree[l*n+j];
    }
    void peel() {
        while (!todo.empty()) {
            int i = todo.back();
            todo.pop_back();
            if (!live[i]) continue;
            live[i] = 0;
            for (int off: {0,n}) {
                for (int j: adj[i+off]) {
                    if (live[j] && --degree[j+off]==0) todo.push_back(j);
                }
            }
        }
    }
    int lmcc() {
        std::fill(block.begin(),block.end(),0);
        int old = 1;
        for (int r=0;;++r) {
            std::fill(next.begin(),next.end(),-1);
            int groups=0, largest=0;
            for (int i=0;i<n;++i) {
                if (!live[i] || next[i]>=0) continue;
                int len=1;
                queue[0]=i;
                next[i]=groups;
                for (int q=0;q<len;++q) {
                    int u=queue[q];
                    for (int v:adj[(r%2)*n+u]) {
                        if (live[v] && next[v]<0 && block[v]==block[i]) {
                            queue[len++]=v;
                            next[v]=groups;
                        }
                    }
                }
                largest=std::max(largest,len);
                ++groups;
            }
            if (r && groups==old) return largest;
            old=groups;
            block.swap(next);
        }
    }
};

extern "C" int check(int n, int m, const int *edges, int steps, const int *actions,
                     const int *ranks, const int *live, const double *prices,
                     int unit, double *out) {
    Duplex d(n);
    double sum[2]={0,0};
    for (int x=0;x<m;++x) {
        int l=edges[3*x], i=edges[3*x+1], j=edges[3*x+2];
        if (l<0 || l>1 || i<0 || i>=j || j>=n) return -1;
        d.connect(l,i,j);
        sum[l]+=2;
    }
    auto original = d.degree;
    for (int i=0;i<n;++i)
        if (original[i]==0 || original[i+n]==0) d.todo.push_back(i);
    double area=0,threshold=0;
    for (int t=0;t<=steps;++t) {
        d.peel();
        int r=d.lmcc();
        if (r!=ranks[t] || live[t]!=std::count(d.live.begin(),d.live.end(),1)) return t+1;
        if (t==steps) {
            if (r>1) return -2;
            break;
        }
        int i=actions[t];
        if (r<=1 || i<0 || i>=n || !d.live[i]) return -3;
        double price = unit ? 1./n : .5*(original[i]/sum[0]+original[n+i]/sum[1]);
        if (std::abs(price-prices[t])>1e-7) return -4;
        area+=price*ranks[t+1]/ranks[0];
        if (r*r>ranks[0]) threshold+=price;
        d.todo.push_back(i);
    }
    out[0]=area;
    out[1]=threshold;
    return 0;
}
