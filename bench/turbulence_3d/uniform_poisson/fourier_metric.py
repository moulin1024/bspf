"""Toeplitz Fourier stiffness blocks plus the exact spline-space cross terms."""
from time import perf_counter

import cupy as cp
import numpy as np
from scipy.fft import next_fast_len
from scipy.linalg import matmul_toeplitz
from scipy.special import spherical_jn
from numpy.polynomial import Chebyshev, Legendre

from span_moments import native_parts
from poisson_moments import metric_cores


class AxisBlocks:
    def __init__(self,V,tables):
        n=len(V)
        if n%2!=1:
            raise ValueError('The benchmark uses odd grids with paired Fourier modes')
        x,spline,fit=native_parts(n)
        H=fit@V
        H[:,0]=0
        self.samples=V-spline(x)@H
        F=np.fft.fftshift(np.fft.fft(self.samples,axis=0),axes=0)/n
        omega=2*np.pi*(n-1)/n
        self.derivative=1j*omega*np.arange(-(n//2),n//2+1)
        # Both spline test and trial coefficients factor through this row space.
        _,_,vt=np.linalg.svd(H,full_matrices=False)
        self.Q=vt.T.copy()
        self.nfft=next_fast_len(2*n-1)
        w=omega*np.arange(n)/2
        degree=len(tables[0,0])-1
        ell=np.arange(degree+1)
        integ=spherical_jn(ell[:,None],w)*(-1j)**ell[:,None]*np.exp(-1j*w)
        leg=np.stack([Chebyshev.basis(k).convert(kind=Legendre).coef.tolist()+[0.]*(degree-k)
                      for k in range(degree+1)])
        col=leg@integ
        kernel=np.zeros((degree+1,self.nfft),complex)
        kernel[:,:n]=col
        kernel[:,1-n:]=col[:,1:][:,::-1].conj()
        self.symbol=np.fft.fft(kernel,axis=1)
        self.cross={}
        self.reconstruction={}
        for (a,b),grams in tables.items():
            Fa=F if not a else self.derivative[:,None]*F
            Fb=F if not b else self.derivative[:,None]*F
            left=[];right=[];error=[]
            for c,gram in zip(col,grams):
                fourier=(Fa.conj().T@matmul_toeplitz((c,c.conj()),Fb)).real
                mixed=gram-fourier
                # mixed = Q Q^T mixed + (I-Q Q^T) mixed Q Q^T.
                l=self.Q.T@mixed
                r=(mixed-self.Q@l)@self.Q
                left.append(l);right.append(r)
                error.append(np.linalg.norm(mixed-self.Q@l-r@self.Q.T)/np.linalg.norm(gram))
            self.cross[a,b]=(np.stack(left),np.stack(right))
            self.reconstruction[str((a,b))]=float(max(error))
        self.samples=cp.asarray(self.samples)
        self.Q=cp.asarray(self.Q)
        self.derivative=cp.asarray(self.derivative)

    def factor(self,coeff,pair):
        # coeff axes: outgoing channel, incoming channel, metric degree.
        no,ni,_=coeff.shape
        n=len(self.samples)
        q=self.Q.shape[1]
        def pack(arr):
            a=np.tensordot(coeff,arr,axes=([-1],[0]))
            return cp.asarray(a.transpose(0,2,1,3).reshape(no*a.shape[2],ni*a.shape[3]))
        l,r=map(pack,self.cross[pair])
        symbol=cp.asarray((coeff@self.symbol).transpose(2,0,1).copy())
        def apply(x):
            B=x.shape[2]
            out=cp.empty((no,n,B))
            # Bound the padded complex FFT and rank-channel working sets.
            for j in range(0,B,2048):
                sl=slice(j,j+2048)
                v=cp.ascontiguousarray(x[:,:,sl]);m=v.shape[-1]
                f=cp.fft.fftshift(cp.fft.fft(self.samples@v,axis=1),axes=1)/n
                if pair[1]: f*=self.derivative[None,:,None]
                spec=cp.fft.fft(f,n=self.nfft,axis=1)
                response=(symbol@spec.transpose(1,0,2)).transpose(1,0,2)
                h=cp.fft.ifft(response,axis=1)[:,:n,:]
                if pair[0]:h*=self.derivative.conj()[None,:,None]
                grid=cp.fft.ifft(cp.fft.ifftshift(h,axes=1),axis=1).real
                y=self.samples.T@grid
                y+=self.Q@(l@v.reshape(ni*n,m)).reshape(no,q,m)
                y+=(r@(self.Q.T@v).reshape(ni*q,m)).reshape(no,n,m)
                out[:,:,sl]=y
            return out
        return apply


def timed(function):
    cp.cuda.get_current_stream().synchronize()
    start=perf_counter()
    value=function()
    cp.cuda.get_current_stream().synchronize()
    return value,perf_counter()-start


class FourierExperiment:
    def __init__(self,axes=(0,1,2)):
        self.axes=axes
        self.stats={}

    def __call__(self,terms,metrics,V,tables,reference):
        start=perf_counter()
        blocks=AxisBlocks(V,tables)
        n=len(V)
        plans=[]
        for (a,b),coeff in metrics:
            l,c,r=metric_cores(coeff)
            # Right contraction expands channels; left contraction reduces them.
            cores=(l[None,:,:],c,r[:,None,:])
            for left,right in ([(a,b)] if a==b else [(a,b),(b,a)]):
                factors=[blocks.factor(cores[j],(int(j==left),int(j==right)))
                         if j in self.axes else None for j in range(3)]
                plans.append(factors)
        def apply(u):
            y=cp.zeros_like(u)
            for (l,c,r,(rl,rr,_,_,_)),(L,C,R) in zip(terms,plans):
                v=u.reshape(n*n,n).T
                v=R(v[None,:,:]) if R else r@v
                v=v.reshape(rr,n,n,n).transpose(0,3,2,1).reshape(rr,n,n*n)
                v=C(v) if C else c@v.reshape(rr*n,-1)
                v=v.reshape(rl,n,n,n).transpose(0,2,1,3).reshape(rl,n,n*n)
                y+=(L(v) if L else l@v.reshape(rl*n,-1)).reshape(n,n,n)
            return y
        cp.cuda.get_current_stream().synchronize()
        self.stats['structured_setup_s']=perf_counter()-start
        self.stats['gram_relative_defects']=blocks.reconstruction
        probe=cp.random.RandomState(493).standard_normal((n,n,n))
        probe[0,0,0]=0.
        expected=reference(probe);got=apply(probe)
        defect=float(cp.linalg.norm(expected-got)/cp.linalg.norm(expected))
        self.stats['random_operator_relative_defect']=defect
        if not defect<2e-10:raise ValueError(('operator mismatch',self.stats))
        for label,fn in [('dense',reference),('structured',apply)]:
            self.stats[label+'_apply_samples_s']=[timed(lambda:fn(probe))[1] for _ in range(3)]
        print(self.stats,flush=True)
        return apply
