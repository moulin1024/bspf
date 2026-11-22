"""CUDA graph corrections for the uniform degree-nine BSPF Galerkin operator."""


import ctypes as ct
from ctypes.util import find_library
from weakref import finalize

import cupy as cp
from compiled_metric_tensor import apply_packed


class StreamGemm:
    """Row-major SGEMM with one cuBLAS handle bound to a capture stream."""
    def __init__(self,stream):
        major=cp.cuda.runtime.runtimeGetVersion()//1000
        self.lib=ct.CDLL(find_library('cublas') or f'libcublas.so.{major}')
        self.handle=ct.c_void_p()
        self.check(self.lib.cublasCreate_v2(ct.byref(self.handle)))
        finalize(self,self.lib.cublasDestroy_v2,self.handle)
        self.check(self.lib.cublasSetStream_v2(self.handle,ct.c_void_p(stream.ptr)))
        self.check(self.lib.cublasSetMathMode(self.handle,3))
        self.one=ct.c_float(1)
        self.zero=ct.c_float(0)

    @staticmethod
    def check(status):
        if status:raise RuntimeError(f'cuBLAS status {status}')

    def __call__(self,a,b,transpose=False):
        m,k=a.shape[-2:]
        n=b.shape[-2] if transpose else b.shape[-1]
        if (b.shape[-1] if transpose else b.shape[-2])!=k:raise ValueError('GEMM shape')
        out=cp.empty((*a.shape[:-2],m,n),cp.float32)
        ptr=lambda x:ct.c_void_p(x.data.ptr)
        prefix=(self.handle,int(transpose),0,n,m,k,ct.byref(self.one),ptr(b),b.shape[-1])
        if a.ndim==2:
            status=self.lib.cublasSgemm_v2(*prefix,ptr(a),k,ct.byref(self.zero),ptr(out),n)
        else:
            stride=ct.c_longlong
            status=self.lib.cublasSgemmStridedBatched(*prefix,stride(n*k),ptr(a),k,stride(m*k),
                        ct.byref(self.zero),ptr(out),n,stride(m*n),a.shape[0])
        self.check(status)
        return out


def batched_metric(terms,cap,gemm,k):
    """One input GEMM, batched middle GEMMs, and a single output reduction."""
    n=terms[0][3][-1]
    t=len(terms)
    left=cp.zeros((k,t,cap,k),dtype=cp.float32)
    mid=cp.zeros((t,cap,k,cap,k),dtype=cp.float32)
    right=cp.zeros((t,cap,k,k),dtype=cp.float32)
    for j,(l,c,r,(rl,rr,_,_,_)) in enumerate(terms):
        a,b=min(cap,rl),min(cap,rr)
        left[:n,j,:a,:n]=l.reshape(n,rl,n)[:,:a]
        mid[j,:a,:n,:b,:n]=c.reshape(rl,n,rr,n)[:a,:,:b]
        right[j,:b,:n,:n]=r.reshape(rr,n,n)[:b]
    l=left.reshape(k,-1)
    c=mid.reshape(t,cap*k,cap*k)
    r=right.reshape(-1,k)
    def apply(x):
        y=gemm(x.reshape(k*k,k),r,True)
        y=y.reshape(k,k,t,cap,k).transpose(2,3,1,0,4).reshape(t,cap*k,k*k)
        y=gemm(c,y)
        y=y.reshape(t,cap,k,k,k).transpose(0,1,3,2,4).reshape(t*cap*k,k*k)
        return gemm(l,y).reshape(k,k,k)
    return apply


def truncated_double(terms,cap):
    approx=[]
    for l,c,r,(rl,rr,n,_,_) in terms:
        a,b=min(cap,rl),min(cap,rr)
        approx.append((cp.ascontiguousarray(l.reshape(n,rl,n)[:,:a]).reshape(n,-1),
                       cp.ascontiguousarray(c.reshape(rl,n,rr,n)[:a,:,:b]).reshape(a*n,b*n),
                       r[:b*n],(a,b,n,n,n)))
    return lambda x:sum(apply_packed(x,t) for t in approx)


def graph_correction(terms,inverse,cap,count,alignment):
    """Capture a fixed-length FP32 PCG correction on a private CUDA stream."""
    stream=cp.cuda.Stream(non_blocking=True)
    stream.wait_event(cp.cuda.get_current_stream().record())
    pool=cp.cuda.MemoryPool()
    with stream, cp.cuda.using_allocator(pool.malloc):
        gemm=StreamGemm(stream)
        n=len(inverse)
        k=(n+alignment-1)//alignment*alignment
        inner=batched_metric(terms,cap,gemm,k)
        diagonal=cp.zeros((k,k,k),dtype=cp.float32)
        diagonal[:n,:n,:n]=inverse
        rhs=cp.zeros_like(diagonal)
        rhs[:n,:n,:n]=1
        rhs[0,0,0]=0
        out=cp.empty_like(rhs)
        def solve(num_steps):
            s=rhs.copy()
            p=diagonal*s
            rz=cp.sum(s*p)
            z=cp.zeros_like(rhs)
            for _ in range(num_steps):
                Ap=inner(p)
                Ap[0,0,0]=0
                step=rz/cp.maximum(cp.sum(p*Ap),tiny)
                z+=step*p
                s-=step*Ap
                t=diagonal*s
                new=cp.sum(s*t)
                p=t+(new/cp.maximum(rz,tiny))*p
                rz=new
            out[:]=z
        tiny=cp.float32(1e-37)
        solve(1)
        stream.synchronize()
        stream.begin_capture()
        solve(count)
        graph=stream.end_capture()
    def correct(defect,scale):
        caller=cp.cuda.get_current_stream()
        stream.wait_event(caller.record())
        with stream:
            rhs[:n,:n,:n]=defect/scale
            graph.launch(stream)
        caller.wait_event(stream.record())
        # Retain the private pool, whose addresses are used by the captured graph.
        _=pool,inner,gemm,rhs,out
        return scale*out[:n,:n,:n]
    return correct


def make_refinement(terms,inverse,full,tolerance=2e-12,alignment=1):
    """Correct in FP64, refreshing the defect against the full metric on step three."""
    ranks=(6,4,0,5,3,2,0,4,2,0)
    operators={k:truncated_double(terms,k) for k in set(ranks) if k}
    steps=7
    correct=graph_correction(terms,inverse,2,steps,alignment)

    def solve(b):
        norm=cp.linalg.norm(b)
        u=cp.zeros_like(b)
        if float(norm)==0:
            return u,0
        defect=b
        for cycle,cap in enumerate(ranks,1):
            scale=cp.linalg.norm(defect)
            delta=correct(defect,cp.maximum(scale,1e-300))
            u+=delta
            if cap:
                defect=defect-operators[cap](delta)
            else:
                defect=b-full(u)
            defect[0,0,0]=0
            if cycle>=4 and float(cp.linalg.norm(defect)/norm)<tolerance:
                return u,cycle*steps
        return None

    return solve
