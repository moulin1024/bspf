"""FC-Gram strong-form Neumann collocation and separable Neumann preconditioner."""
import os
import numpy as np
from scipy.linalg import eig
from sweep import field_name,ROOT,BOX,DATA,coords,transform,kernel_sampler
from petsc_fd.discretization import geometry


def extension(n, d=8):
    with np.load(ROOT/f'fc_poisson/vendor/fcgram_matrices/FCGram_data_d{d}_c25.npz') as table:
        E=np.zeros((n+50,n));E[25:-25]=np.eye(n)
        E[:25,:d]=table['AlQl'];E[-25:,-d:]=table['ArQr']
    freq=2*np.pi*np.fft.fftfreq(n+50,d=1/(n-1))
    return np.fft.fft(E,axis=0),freq


def basis(n,z,d=8):
    E,w=extension(n,d)
    b=(np.exp(1j*(z[:,None]+25/(n-1))*w)@E).real/len(w)
    return b-(b.sum(1,keepdims=True)-1)/n


def solve(n,d=8,timed=False):
    import cupy as cp
    spec,freq=extension(n,d)
    D,D2=[np.fft.ifft((1j*freq[:,None])**j*spec,axis=0).real[25:-25] for j in (1,2)]
    for mat in (D,D2):mat[np.diag_indices(n)]-=mat.sum(1)
    boundary=D[[0,-1]].copy();boundary[0]*=-1
    H=np.linalg.inv(boundary[:,[0,-1]])
    E=np.empty((n,n-2));E[1:-1]=np.eye(n-2);E[[0,-1]]=-H@boundary[:,1:-1]
    lam,V=eig(-D2[1:-1]@E);Vi=np.linalg.inv(V)
    null=np.argmin(abs(lam));lam[null]=0
    den=lam[:,None,None]+lam[None,:,None]+lam[None,None,:];den[null,null,null]=np.inf
    vol_constant=Vi[null].sum()**3
    V,Vi,invden,E,H,D,D2=map(cp.asarray,(V,Vi,1/den,E,H,D,D2))
    z=cp.linspace(0,1,n);ref=coords(z,z,z,cp)
    X,G,drift,det=geometry(ref,BOX,cp)
    J=BOX.map(ref,cp)[1];inv=cp.linalg.inv(J)
    if field_name()!='vortex_pressure':
        from mixed import Field
        _,rhs,grad=Field(name=field_name()).values(X);conv=-grad
    else:
        data=kernel_sampler(np.load(DATA)['eddies'])(X);rhs=data[...,3].copy();conv=data[...,4:7]
    # At edges/corners, keep the face equation for the highest coordinate index.
    for i in range(3):
        for k,sgn in [(0,-1),(-1,1)]:
            sl=[slice(None)]*3;sl[2-i]=k;sl=tuple(sl)
            normal=sgn*inv[sl][...,i,:]/cp.sqrt(G[sl][...,i,i,None])
            rhs[sl]=-cp.sum(normal*conv[sl],axis=-1)
    def diff(u,i,mat):
        return cp.moveaxis(cp.moveaxis(u,2-i,-1)@mat.T,-1,2-i)
    interior=(slice(1,-1),)*3
    def op(u):
        g=[diff(u,i,D) for i in range(3)]
        v=-sum(G[...,i,i]*diff(u,i,D2)+drift[...,i]*g[i] for i in range(3))
        for i in range(3):
            for j in range(i+1,3):v-=2*G[...,i,j]*diff(g[j],i,D)
        v[interior]+=u.mean()
        for i in range(3):
            for side,sgn in [(0,-1),(-1,1)]:
                sl=[slice(None)]*3;sl[2-i]=side;sl=tuple(sl)
                v[sl]=sgn*sum(G[sl][...,i,j]*g[j][sl] for j in range(3))/cp.sqrt(G[sl][...,i,i])
        return v
    def pre(b):
        lift=cp.zeros_like(b)
        for i in range(3):
            view=cp.moveaxis(lift,2-i,-1);load=cp.moveaxis(b,2-i,-1)
            view[...,[0,-1]]=view[...,1:-1]@E[[0,-1]].T+load[...,[0,-1]]@H.T
        v=b[interior]+sum(diff(lift,i,D2)[interior] for i in range(3))
        modes=transform(v,Vi,Vi,Vi,cp)
        shift=(modes[null,null,null]/vol_constant).real
        # V^-1 1 has only one nonzero entry (up to eigensolver precision).
        corr=transform(modes*invden,V,V,V,cp).real
        u=lift+transform(corr,E,E,E,cp)
        return u+(shift-u.mean())
    from cupyx.scipy.sparse.linalg import LinearOperator,gmres
    shape=(n**3,n**3)
    A=LinearOperator(shape,matvec=lambda v:op(v.reshape((n,)*3)).ravel(),dtype=float)
    M=LinearOperator(shape,matvec=lambda v:pre(v.reshape((n,)*3)).ravel(),dtype=float)
    b=rhs.ravel();hist=[]
    def iterate():
        hist.clear()
        return gmres(A,b,M=M,tol=5e-11,restart=30,maxiter=300,callback=hist.append,callback_type='pr_norm')
    timing={}
    if timed:
        from gpu_timing import warm_solve
        (x,flag),samples=warm_solve(iterate)
        timing=dict(linear_samples_seconds=samples)
    else:x,flag=iterate()
    residual=float(cp.linalg.norm(b-A@x)/cp.linalg.norm(b))
    if flag or residual>2e-9:raise ValueError((flag,residual))
    shift=float(x.mean())
    return cp.asnumpy(x.reshape((n,)*3)-shift),dict(**timing,residual=residual,compatibility_source_correction=shift,
        load_rms=float(cp.sqrt(cp.mean(rhs[interior]**2))))
