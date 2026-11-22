"""Mean-zero Neumann pressure MMS with an oblique physical wave and signed Gaussians."""
import json
from pathlib import Path
import numpy as np
import cupy as cp
from generate import ROOT, BOX

DEST=Path(__file__).with_name('mixed_mms')
DATA=ROOT/'evidence/gaussian_mixture_400_400components/modes.npz'
K=2*np.pi*np.array([3.,-2.,4.])

# Return wave, Gaussian sum, negative Gaussian Laplacian, and the Gaussian gradient.
_components=cp.RawKernel(r"""
extern "C" __global__ void components(const double* x,const double* a,int n,int m,double* out){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
 double g=0,f=0,grad[3]={};
 for(int j=0;j<m;j++){
  const double *v=a+5*j; double r[3],s2=v[3]*v[3],r2=0;
  for(int k=0;k<3;k++){r[k]=x[3*i+k]-v[k];r2+=r[k]*r[k];}
  double u=v[4]*exp(-0.5*r2/s2);
  g+=u;f+=u*(3-r2/s2)/s2;
  for(int k=0;k<3;k++)grad[k]-=u*r[k]/s2;
 }
 out[5*i]=g;out[5*i+1]=f;for(int k=0;k<3;k++)out[5*i+2+k]=grad[k];
}""",'components')


class Field:
    def __init__(self, calibrated=True, name='mixed_mms'):
        self.name=name
        if name not in ('mixed_mms','wave_mms','gaussian_mms'):
            raise ValueError(name)
        if name=='mixed_mms':
            with np.load(DATA) as d:
                sig=d['gaussian_sigmas']; assert len(sig)==400 and np.all(sig==sig[:,0,None])
                self.params=cp.asarray(np.column_stack((d['gaussian_centers'],sig[:,0],d['gaussian_amplitudes'])))
        self.k=cp.asarray(K)
        self.scale,self.mean=1.,0.
        if calibrated:
            meta=json.loads((DEST.with_name(name)/'definition.json').read_text())
            self.scale,self.mean=meta['gaussian_multiplier'],meta['pressure_mean_before_centering']
            if name=='gaussian_mms':
                with np.load(DEST.with_name(name)/meta['coefficients']) as d:
                    self.params=cp.asarray(np.column_stack((d['centers'],d['widths'],d['amplitudes'])))

    def gaussian_components(self,x):
        x=cp.ascontiguousarray(cp.asarray(x,dtype=cp.float64));shape=x.shape[:-1]
        count=x.size//3;v=cp.empty(shape+(5,))
        _components(((count+127)//128,),(128,),(x,self.params,np.int32(count),np.int32(len(self.params)),v))
        return v

    def components(self,x):
        phase=x@self.k+.37
        return cp.sin(phase),cp.cos(phase),self.gaussian_components(x)

    def values(self,x):
        if self.name=='wave_mms':
            phase=x@self.k+.37
            wave=cp.sin(phase)
            return wave-self.mean,float(K@K)*wave,cp.cos(phase)[...,None]*self.k
        if self.name=='gaussian_mms':
            g=self.gaussian_components(x)
            return self.scale*g[...,0]-self.mean,self.scale*g[...,1],self.scale*g[...,2:]
        wave,cos,g=self.components(x)
        return (wave+self.scale*g[...,0]-self.mean, float(K@K)*wave+self.scale*g[...,1],
                cos[...,None]*self.k+self.scale*g[...,2:])

    def weak_load(self,z,w,B,trace=None):
        from sweep import coords,transform
        q=len(z);B=cp.asarray(B);z,w=cp.asarray(z),cp.asarray(w)
        measure=cp.empty((q,q,q));vol_rhs=cp.empty_like(measure)
        for j in range(0,q,6):
            s=slice(j,j+6)
            X,_,det=BOX.map(coords(z,z,z[s],cp),cp)
            measure[s]=det*w[s,None,None]*w[None,:,None]*w[None,None,:]
            vol_rhs[s]=measure[s]*self.values(X)[1]
        b=transform(vol_rhs,B.T,B.T,B.T,cp)
        compatibility=vol_rhs.sum()
        for axis in range(3):
            for side,idx in [(0,0),(1,-1)]:
                lines=[z,z,z];lines[axis]=cp.asarray([float(side)])
                X,J,det=BOX.map(coords(*lines,cp),cp)
                area=(2*side-1)*det[...,None]*cp.linalg.inv(J)[...,axis,:]
                flux=cp.sum(self.values(X)[2]*area,axis=-1).squeeze(axis=2-axis)
                sl=[slice(None)]*3;sl[2-axis]=idx
                face=flux*w[:,None]*w[None,:]
                compatibility+=face.sum()
                face_load=B.T@face@B
                if trace is None:b[tuple(sl)]+=face_load
                else:
                    face_load=cp.expand_dims(face_load,2-axis)
                    shape=[1,1,1];shape[2-axis]=B.shape[1]
                    b+=face_load*trace[side].reshape(shape)
        correction=float((b.sum() if trace is None else compatibility)/measure.sum())
        b-=correction*transform(measure,B.T,B.T,B.T,cp)
        return b,correction


def calibrate():
    from sweep import gauss,coords
    field=Field(False);checks=[]
    for q in (96,144):
        z,w=gauss(q);z,w=cp.asarray(z),cp.asarray(w);sums=np.zeros(5)
        for i in range(0,q,6):
            sl=slice(i,i+6)
            X,_,det=BOX.map(coords(z,z,z[sl],cp),cp)
            weight=det*w[sl,None,None]*w[None,:,None]*w[None,None,:]
            wave,_,v=field.components(X);g=v[...,0]
            sums+=cp.asnumpy(cp.stack([weight.sum(),(weight*wave).sum(),(weight*g).sum(),
                                        (weight*wave**2).sum(),(weight*g**2).sum()]))
        _,mw,mg,vw,vg=sums/sums[0]
        scale=float(np.sqrt((vw-mw**2)/(vg-mg**2)))
        checks.append(dict(q=q,gaussian_multiplier=scale,pressure_mean_before_centering=float(mw+scale*mg)))
    if abs(checks[0]['gaussian_multiplier']/scale-1)>1e-7:raise ValueError(checks)
    field.scale,field.mean=scale,checks[-1]['pressure_mean_before_centering']
    x=cp.vstack((field.params[:,:3],cp.asarray(BOX.map(np.random.default_rng(503).random((300,3)))[0])))
    pressure,f,grad=field.values(x);h=1.e-4;lap=0.;grad_fd=[]
    for d in h*cp.eye(3):
        a,b,c,e=[field.values(x+j*d)[0] for j in (-2,-1,1,2)]
        lap+=(-a+16*b-30*pressure+16*c-e)/(12*h*h)
        grad_fd.append((a-8*b+8*c-e)/(12*h))
    rel=lambda a,b:float(cp.linalg.norm(a-b)/cp.linalg.norm(b))
    err=rel(-lap,f);ge=rel(cp.stack(grad_fd,axis=-1),grad)
    if max(err,ge)>1e-7:raise ValueError((err,ge))
    meta=dict(**checks[-1],quadrature_checks=checks,wavevector=K.tolist(),phase=.37,seed=400,components=400,
              relative_laplacian_check=err,relative_gradient_check=ge)
    write_coefficients(meta)
    (DEST/'definition.json').write_text(json.dumps(meta,indent=2)+'\n')
    separate={
        'wave_mms':dict(pressure_mean_before_centering=float(mw), gaussian_multiplier=0.,
                        wavevector=K.tolist(),phase=.37),
        'gaussian_mms':dict(pressure_mean_before_centering=float(scale*mg), gaussian_multiplier=scale,
                            seed=400,components=400,coefficients='../mixed_mms/field.npz'),
    }
    for name,spec in separate.items():
        folder=DEST.with_name(name)
        folder.mkdir(exist_ok=True)
        (folder/'definition.json').write_text(json.dumps(dict(field=name,q=q,**spec),indent=2)+'\n')
    print(meta,flush=True)

def write_coefficients(meta):
    with np.load(DATA) as d:
        np.savez(DEST/'field.npz', centers=d['gaussian_centers'], widths=d['gaussian_sigmas'][:,0],
                 amplitudes=d['gaussian_amplitudes'], wavevector=K, phase=meta['phase'],
                 gaussian_multiplier=meta['gaussian_multiplier'], mean=meta['pressure_mean_before_centering'],
                 geometry_amplitudes=BOX.amplitudes)


if __name__=='__main__':calibrate()
