// One block per pose. Keep witnesses and the obstacle minimum on chip,
// then write one complete [pose, distance, world gradient] row for acados.
#include <cuda_runtime.h>
#include <algorithm>
#include <limits>
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <memory>
#include <torch/library.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

namespace {
constexpr unsigned FULL = 0xffffffffu;
constexpr int THREADS = 128;

template<class T> struct XY { T x, y; };
template<class T> struct Result { T distance, x, y, yaw; };

template<class T> __device__ XY<T> sub(XY<T> a, XY<T> b) { return {a.x-b.x, a.y-b.y}; }
template<class T> __device__ XY<T> mul(T k, XY<T> v) { return {k*v.x, k*v.y}; }
template<class T> __device__ T dot(XY<T> a, XY<T> b) { return a.x*b.x + a.y*b.y; }
template<class T> __device__ T cross(XY<T> a, XY<T> b) { return a.x*b.y - a.y*b.x; }
template<class T> __device__ XY<T> local(XY<T> p, T c, T s) {
    // Match the order of the two-term products in the reference torch.bmm.
    return {fma(s, p.y, c*p.x), fma(c, p.y, -s*p.x)};
}
template<int W, class T> __device__ XY<T> broadcast(XY<T> v, int i) {
    return {__shfl_sync(FULL, v.x, i, W), __shfl_sync(FULL, v.y, i, W)};
}

// Sum gradients for tied obstacle minima. The comparison key is -distance.
template<class T> struct Best {
    T key = -std::numeric_limits<T>::infinity();
    XY<T> xy = {0,0};
    T yaw = 0, count = 0;

    __device__ void add(T k, XY<T> v, T a, T votes=T(1)) {
        if (k > key) {
            key = k; xy = v; yaw = a; count = votes;
        } else if (k == key) {
            xy.x += v.x; xy.y += v.y; yaw += a; count += votes;
        }
    }
    template<int W> __device__ void reduce() {
        #pragma unroll
        for (int offset = W/2; offset; offset /= 2) {
            T k = __shfl_xor_sync(FULL, key, offset, W);
            XY<T> v = {__shfl_xor_sync(FULL, xy.x, offset, W),
                       __shfl_xor_sync(FULL, xy.y, offset, W)};
            T a = __shfl_xor_sync(FULL, yaw, offset, W);
            T n = __shfl_xor_sync(FULL, count, offset, W);
            add(k, v, a, n);
        }
    }
};

// For separated convex sets every closest pair has the same residual.
// The endpoints of the set of closest witnesses occur in the two pools
// of vertex/segment candidates. Keep both yaw extrema, independent of
// how often an endpoint occurs. The common scale 1/d is applied at the end.
template<class T> struct Nearest {
    T key = -std::numeric_limits<T>::infinity();
    XY<T> xy = {0,0};
    T lo=0, hi=0;
    __device__ void add(T k, XY<T> r, T l, T h) {
        if (k>key) { key=k; xy=r; lo=l; hi=h; }
        else if (k==key) { lo=fmin(lo,l); hi=fmax(hi,h); }
    }
    template<int W> __device__ void reduce() {
        #pragma unroll
        for (int step=W/2; step; step/=2) {
            T k=__shfl_xor_sync(FULL,key,step,W);
            XY<T> v={__shfl_xor_sync(FULL,xy.x,step,W),
                     __shfl_xor_sync(FULL,xy.y,step,W)};
            T l=__shfl_xor_sync(FULL,lo,step,W), h=__shfl_xor_sync(FULL,hi,step,W);
            add(k,v,l,h);
        }
    }
};

template<class T>
__device__ void segment(Nearest<T>& best, XY<T> p, XY<T> a, XY<T> b,
                        T length, XY<T> normal, T sign) {
    XY<T> rel = sub(p,a);
    T along = cross(rel, normal);
    XY<T> r = along > 0 ? sub(p,b) : rel;
    if (along > 0 && along < length) r = mul(dot(rel,normal),normal);
    XY<T> grad = mul(sign, r);
    T mom = cross(p,grad);
    best.add(-dot(r,r), grad, mom, mom);
}

template<class T> __device__ T proj(XY<T> p, XY<T> n) {
    return fma(p.y,n.y,p.x*n.x);
}

template<class T> struct Interval {
    T lo = std::numeric_limits<T>::infinity(), hi = -std::numeric_limits<T>::infinity();
    __device__ void include(XY<T> p, XY<T> n) {
        T m=cross(p,n);
        lo=fmin(lo,m);
        hi=fmax(hi,m);
    }
    template<int W> __device__ void reduce() {
        #pragma unroll
        for (int s=W/2; s; s/=2) {
            lo=fmin(lo,__shfl_xor_sync(FULL,lo,s,W));
            hi=fmax(hi,__shfl_xor_sync(FULL,hi,s,W));
        }
    }
};

// Visit distinct winning directions only. Every lane participates in
// shuffles and ballots, including padded tiles and already completed tiles.
template<int W, class T>
__device__ Result<T> matched(T gap,T kgR,T kgO,XY<T> nr,XY<T> no,
                             T oppMax,T oppMin,XY<T> a,XY<T> b,bool ok,const XY<T>* V) {
    int lane=threadIdx.x%W, shift=(threadIdx.x%32)-lane;
    unsigned tile=((1u<<W)-1u)<<shift;
    bool valid=isfinite(gap) && gap<=0;
    unsigned rm=__ballot_sync(FULL,valid && kgR==gap)&tile;
    unsigned om=__ballot_sync(FULL,valid && kgO==gap)&tile;
    T x=0,y=0,yaw=0,count=0;
    while (__any_sync(FULL,(rm|om)!=0)) {
        bool live=(rm|om)!=0;
        int j=live?__ffs(rm?rm:om)-1-shift:0;
        XY<T> g=broadcast<W>(rm?nr:no,j);
        T limit=__shfl_sync(FULL,rm?oppMax:oppMin,j,W);
        unsigned rf=rm&__ballot_sync(FULL,nr.x==g.x && nr.y==g.y);
        unsigned of=om&__ballot_sync(FULL,no.x==g.x && no.y==g.y);
        unsigned bit=1u<<(shift+lane);
        // Generating edges contribute both endpoints. On the opposite
        // polygon, use exactly the same projection as in the gap test.
        Interval<T> R,O;
        if (lane<4) {
            if (rf&bit) {
                R.include(V[lane],g);
                R.include(V[(lane+1)%4],g);
            } else if (!rf && proj(V[lane],g)==limit) R.include(V[lane],g);
        }
        if (of&bit) {
            O.include(a,g); O.include(b,g);
        } else if (!of && ok) {
            if (proj(a,g)==limit) O.include(a,g);
            if (proj(b,g)==limit) O.include(b,g);
        }
        R.template reduce<W>();
        O.template reduce<W>();
        if (live) {
            T L=fmax(R.lo,O.lo), U=fmin(R.hi,O.hi);
            T tol=T(16)*std::numeric_limits<T>::epsilon()*(fabs(L)+fabs(U)+fabs(limit)+fabs(gap));
            T m=isfinite(L)&&isfinite(U)&&L<=U+tol ? T(.5)*L+T(.5)*U
                                                   : std::numeric_limits<T>::quiet_NaN();
            x+=g.x; y+=g.y; yaw+=m; count+=1;
        }
        rm&=~rf; om&=~of;
    }
    T w=count>0?T(1)/count:T(0);
    return {gap,x*w,y*w,yaw*w};
}

template<int W, class T>
__device__ __forceinline__ Result<T> evaluate_pair(
    const XY<T>* A, const XY<T>* B, const bool* valid, XY<T> origin, T c, T s,
    const XY<T>* V, const XY<T>* N, const T* lengths, const T* poly_min,
    int cluster, int edges) {
    int lane = threadIdx.x % W;
    int idx = cluster*edges + lane;
    bool ok = lane < edges && valid[idx];
    XY<T> zero = {0,0};
    XY<T> aw = ok ? A[idx] : zero, bw = ok ? B[idx] : zero;
    XY<T> e = sub(bw,aw);
    T len = ok ? hypot(e.x,e.y) : T(-1);
    XY<T> n = len > 0 ? local(XY<T>{-e.y/len,e.x/len},c,s) : zero;
    XY<T> a = local(sub(aw,origin),c,s), b = local(sub(bw,origin),c,s);

    // Each lane owns an obstacle edge. The first four lanes also own a
    // robot vertex and the SAT axis of its outgoing edge.
    int r = lane % 4;
    XY<T> v = V[r], axis = N[r];
    Nearest<T> closest;
    const T inf=std::numeric_limits<T>::infinity();
    T omin=inf,omax=-inf,oppMax=-inf;
    #pragma unroll 1
    for (int j=0; j<W; ++j) {
        XY<T> p = broadcast<W>(a,j);
        XY<T> q = broadcast<W>(b,j);
        XY<T> nj = broadcast<W>(n,j);
        T lj = __shfl_sync(FULL,len,j,W);
        if (lj>=0) {
            T vproj=dot(p,n);
            omin=fmin(omin,vproj);
            omax=fmax(omax,vproj);
            if (lane<4) {
                segment(closest,v,p,q,lj,nj,T(1));
                oppMax=fmax(oppMax,fmax(proj(p,axis),proj(q,axis)));
            }
        }
    }
    // A CCW footprint edge has inward normal axis. For the obstacle
    // take the outward direction of the actual generating edge.
    T kgR=lane<4 && lengths[r]>0 ? poly_min[r]-oppMax : -inf;
    T own=dot(a,n);
    bool flip=own-omin<omax-own;
    XY<T> no=flip?mul(T(-1),n):n;
    T oppMin=inf;
    if (ok) {
        #pragma unroll
        for (int j=0; j<4; ++j) {
            XY<T> start=V[j], end=V[(j+1)%4];
            segment(closest,a,start,end,lengths[j],N[j],T(-1));
            segment(closest,b,start,end,lengths[j],N[j],T(-1));
            oppMin=fmin(oppMin,proj(start,no));
        }
    }
    T kgO=len>0?oppMin-(flip?-omin:omax):-inf;
    T gap=fmax(kgR,kgO);
    #pragma unroll
    for (int s2=W/2; s2; s2/=2)
        gap=fmax(gap,__shfl_xor_sync(FULL,gap,s2,W));
    closest.template reduce<W>();
    Result<T> sat={gap,0,0,0};
    if (__any_sync(FULL,isfinite(gap) && gap<=0))
        sat=matched<W>(gap,kgR,kgO,axis,no,oppMax,oppMin,a,b,ok,V);
    if (!isfinite(gap)) return {inf,0,0,0};
    if (gap<=0) return sat;
    T d=sqrt(-closest.key), inv=d>0?T(1)/d:T(0);
    return {d,closest.xy.x*inv,closest.xy.y*inv,
            (T(.5)*closest.lo+T(.5)*closest.hi)*inv};
}

template<int W, class T, bool mapped>
__global__ void batch_query(
    const XY<T>* A, const XY<T>* B, const bool* valid, const T* poses,
    const XY<T>* V, const XY<T>* N, const T* lengths, const T* poly_min,
    int clusters, int edges, T* params) {
    const int tid = threadIdx.x;
    const T* pose = poses + 3*blockIdx.x;
    // With mapped I/O, fetch each pose once over PCIe. All lanes then read
    // the same three values from the block, including the final writer.
    __shared__ T staged[3];
    if constexpr (mapped) {
        if (tid < 3) staged[tid] = pose[tid];
        __syncthreads();
        pose = staged;
    }
    const T c = cos(pose[2]), s = sin(pose[2]);
    const XY<T> origin = {pose[0],pose[1]};
    // Tile large scenes in shared memory. Accumulate obstacle k on lane
    // k % THREADS in the same order as the original two-kernel reduction.
    __shared__ Result<T> pairs[THREADS];
    Best<T> best;
    for (int base=0; base<clusters; base+=THREADS) {
        const int count = min(THREADS, clusters-base);
        for (int offset=0; offset<count; offset+=blockDim.x/W) {
            const int k = offset + tid/W;
            // Padded tiles must participate in every full-warp shuffle.
            Result<T> item = evaluate_pair<W>(A,B,valid,origin,c,s,V,N,lengths,poly_min,
                                               k<count ? base+k : 0, edges);
            if (tid%W==0 && k<count) pairs[k] = item;
        }
        __syncthreads();
        if (tid<count) {
            Result<T> item = pairs[tid];
            if (isfinite(item.distance))
                best.add(-item.distance, {item.x,item.y}, item.yaw);
        }
        if (base+THREADS<clusters) __syncthreads();
    }
    best.template reduce<32>();
    // Store plain scalars, so shared memory needs no dynamic initialization.
    __shared__ T partial[THREADS/32][5];
    if (tid<THREADS && tid%32 == 0) {
        T* dst = partial[tid/32];
        dst[0]=best.key; dst[1]=best.xy.x; dst[2]=best.xy.y;
        dst[3]=best.yaw; dst[4]=best.count;
    }
    __syncthreads();
    if (tid >= 32) return;
    Best<T> acc;
    if (tid < THREADS/32) {
        const T* p = partial[tid];
        acc.add(p[0],{p[1],p[2]},p[3],p[4]);
    }
    acc.template reduce<32>();
    if (tid != 0) return;
    T w = acc.count > 0 ? T(1)/acc.count : T(0);
    XY<T> world = local(mul(w,acc.xy),c,-s);
    T* out = params + 7*blockIdx.x;
    out[0] = origin.x;
    out[1] = origin.y;
    out[2] = pose[2];
    out[3] = acc.count > 0 ? -acc.key : T(1e6);
    out[4] = world.x;
    out[5] = world.y;
    out[6] = w*acc.yaw;
}

using at::Tensor;

// Hold the tensors for the lifetime of a captured graph. The same scene
// layout is shared by the general tensor API and mapped MPC horizons.
struct Scene {
    Tensor A, B, mask, V, N, lengths, poly_min;

    void check(int64_t rows) const {
        TORCH_CHECK(A.is_cuda() && A.dim()==3 && A.size(2)==2 && A.size(0)>0 &&
                    A.size(1)>0 && A.size(1)<=16 && B.sizes()==A.sizes(),
                    "Expected (K,E,2) CUDA edges");
        TORCH_CHECK(A.scalar_type()==at::kFloat || A.scalar_type()==at::kDouble,
                    "Expected float32 or float64");
        TORCH_CHECK(rows>0 && rows<INT_MAX/32 && A.size(0)<INT_MAX/32/rows, "Invalid batch dimensions");
        TORCH_CHECK(mask.device()==A.device() && mask.scalar_type()==at::kBool &&
                    mask.sizes()==A.sizes().slice(0,2), "Invalid mask");
        // A large ROS allocation can expose its first 16 slots without
        // copying them. No thread addresses a lane beyond the tile width.
        const auto stride = mask.stride(0);
        TORCH_CHECK(mask.stride(1)==1 && stride>=A.size(1) && stride<INT_MAX/A.size(0) &&
                    (stride==A.size(1) || A.size(1)==16), "Invalid obstacle stride");
        for (auto arg : {&A, &B})
            TORCH_CHECK(arg->device()==A.device() && arg->scalar_type()==A.scalar_type() &&
                        arg->stride(0)==2*stride && arg->stride(1)==2 && arg->stride(2)==1,
                        "Invalid endpoint layout");
        TORCH_CHECK(V.dim()==2 && V.size(0)==4 && V.size(1)==2 && N.sizes()==V.sizes() &&
                    lengths.numel()==4 && poly_min.numel()==4, "Invalid footprint");
        for (auto arg : {&V, &N, &lengths, &poly_min})
            TORCH_CHECK(arg->device()==A.device() && arg->is_contiguous() &&
                        arg->scalar_type()==A.scalar_type(), "Invalid footprint layout");
    }

    template<class T, bool mapped>
    void launch(int rows, const T* poses, T* params, cudaStream_t stream) const {
        const int clusters = A.size(0), width = A.size(1)<=4 ? 4 : 16;
        const int threads = std::clamp(((clusters*width+31)/32)*32, THREADS, 256);
        auto xy = [](const Tensor& t) { return reinterpret_cast<const XY<T>*>(t.data_ptr<T>()); };
        auto kernel = width==4 ? batch_query<4,T,mapped> : batch_query<16,T,mapped>;
        kernel<<<rows,threads,0,stream>>>(xy(A), xy(B), mask.data_ptr<bool>(), poses, xy(V), xy(N),
            lengths.data_ptr<T>(), poly_min.data_ptr<T>(), clusters, mask.stride(0), params);
    }
};

Tensor evaluate(const Tensor& A, const Tensor& B, const Tensor& mask, const Tensor& poses,
                const Tensor& V, const Tensor& N, const Tensor& lengths, const Tensor& poly_min) {
    Scene scene{A,B,mask,V,N,lengths,poly_min};
    TORCH_CHECK(poses.dim()==2 && poses.size(1)==3 && poses.device()==A.device() &&
                poses.is_contiguous() && poses.scalar_type()==A.scalar_type(), "Invalid CUDA poses");
    const auto rows = poses.size(0);
    scene.check(rows);
    const c10::cuda::CUDAGuard guard(A.device());
    Tensor params = at::empty({rows,7}, A.options());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    if (A.scalar_type()==at::kFloat)
        scene.launch<float,false>(rows, poses.data_ptr<float>(), params.data_ptr<float>(), stream);
    else
        scene.launch<double,false>(rows, poses.data_ptr<double>(), params.data_ptr<double>(), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return params;
}

#include "mpc_engine.cuh"
} // namespace

TORCH_LIBRARY(psdf_ros_witness_2d, m) {
    m.def("evaluate(Tensor A, Tensor B, Tensor mask, Tensor poses, Tensor V, Tensor N, Tensor lengths, Tensor poly_min) -> Tensor");
}
TORCH_LIBRARY_IMPL(psdf_ros_witness_2d, CUDA, m) {
    m.impl("evaluate", &evaluate);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<Engine>(m, "_Engine")
        .def("start", &Engine::start)
        .def("finish", &Engine::finish)
        .def("close", &Engine::close)
        .def_readonly("pending", &Engine::pending);
    m.def("create_mpc", &create_mpc);
}
