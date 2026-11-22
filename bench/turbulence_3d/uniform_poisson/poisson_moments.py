"""Curved 3D Neumann solve using native uniform samples and span product moments."""
import json
import sys
from time import perf_counter

import cupy as cp
import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.linalg import eigh

from pilot import HERE, BOX, Field
from span_moments import span_tables, spline_load_matrix, cell_load_matrix
sys.path.insert(0,str(HERE.parent/'bspf_poisson'))
from compiled_metric_tensor import pack, apply_packed
from metric_tensor_poisson import rank, PAIRS


def tensor(u,a):
    for j in range(3):
        u=cp.moveaxis(cp.moveaxis(u,j,-1)@a.T,-1,j)
    return u


def metric_cores(coeff):
    m=coeff.shape[0]
    u,s,v=np.linalg.svd(coeff.reshape(m,-1),full_matrices=False)
    r=rank(s,5e-15)
    u2,s2,v2=np.linalg.svd((s[:r,None]*v[:r]).reshape(r*m,m),full_matrices=False)
    t=rank(s2,5e-15)
    cores=(u[:,:r].T,u2[:,:t].reshape(r,m,t).transpose(0,2,1),s2[:t,None]*v2[:t])
    return cores


def metric_terms(coeff, tables, pair):
    m=len(coeff)
    cores=metric_cores(coeff)
    factors=tuple(c@tables[int(pair[0]==j),int(pair[1]==j)].reshape(m,-1) for j,c in enumerate(cores))
    n=tables[0,0].shape[-1]
    factors=tuple(a.reshape(*a.shape[:-1],n,n) for a in factors)
    def packed(f):
        a,b,c,shape=pack(f)
        return cp.asarray(a),cp.asarray(b),cp.asarray(c),shape
    terms=[packed(factors)]
    if pair[0]!=pair[1]:
        terms.append(packed(tuple(f.swapaxes(-1,-2) for f in factors)))
    return terms


def run(n,degree=24,load_degree=9,direct_modal=1,benchmark=None,*,accelerated=None,strict=False,alignment=4,
        load_variants=None, fields=None, operator_factory=None, volume_reconstruction=None, acoustic_probe=None,
        transient=None):
    if accelerated is None:
        accelerated=bool(direct_modal and degree==24 and load_degree==9)
    if benchmark:
        cp.cuda.get_current_stream().synchronize()
        setup_start=perf_counter()
    lean_setup=bool(accelerated and (benchmark or acoustic_probe or transient) and direct_modal)
    tables,tail=span_tables(n,0 if lean_setup else degree)
    mass=tables[0,0][0]
    stiff=tables[1,1][0]
    ev,V=eigh(stiff,mass)
    V[:,0]=1/np.sqrt(mass.sum())
    ev[0]=0
    # Assemble in mass-orthonormal coordinates for the singular Neumann solve.
    if accelerated and direct_modal:
        from span_moments import gpu_modal_tables
        modal,_=gpu_modal_tables(n,degree,V)
    elif direct_modal:
        modal,_=span_tables(n,degree,modal_basis=V)
    else:
        modal={key:V.T@table@V for key,table in tables.items()}
    gpuV=cp.asarray(V)
    invt=cp.asarray(np.linalg.inv(V).T)
    den=ev[:,None,None]+ev[None,:,None]+ev[None,None,:]
    den[0,0,0]=np.inf
    inverse=cp.asarray(1/den)
    x=np.linspace(0,1,n)
    design=cp.asarray(chebvander(2*x-1,degree))
    left=cp.asarray(np.linalg.pinv(cp.asnumpy(design)))
    z=cp.asarray(x)
    # All geometry, MMS forcing, and boundary flux samples lie on the original nodes.
    ref=cp.stack(cp.meshgrid(z,z,z,indexing='ij'),axis=-1)
    X,J,det=BOX.map(ref,cp)
    del ref
    if lean_setup:
        inv=cp.empty_like(J)
        for j in range(3):
            area=cp.cross(J[..., :, (j+1)%3],J[..., :, (j+2)%3])
            inv[...,j,:]=area/det[...,None]
        del area
    else:
        inv=cp.linalg.inv(J)
    del J
    terms=[]
    metric_data=[]
    metric_defect=0.
    for a,b in PAIRS:
        g=det*(inv[...,a,:]*inv[...,b,:]).sum(axis=-1)
        coeff=tensor(g,left)
        if not lean_setup:
            metric_defect=max(metric_defect,float(cp.max(abs(tensor(coeff,design)-g))))
        coeff=cp.asnumpy(coeff)
        terms.extend(metric_terms(coeff,modal,(a,b)))
        if operator_factory is not None:
            metric_data.append(((a,b),coeff))
    if acoustic_probe is not None:
        mass_term, = metric_terms(cp.asnumpy(tensor(det,left)),modal,(-1,-1))
        return acoustic_probe(terms, mass_term)
    if lean_setup:
        # Contract the constant test mode already present in the modal Gram tables.
        weights=invt@cp.asarray(modal[0,0][:,0,:].T/V[0,0])
        mom=tensor(tensor(det,left),weights)
    else:
        det_terms=metric_terms(cp.asnumpy(tensor(det,left)),tables,(-1,-1))
        det_mass=lambda u:apply_packed(u,det_terms[0])
        mom=det_mass(cp.ones_like(det))
    volume=mom.sum()
    def op(u):
        return sum(apply_packed(u,t) for t in terms)
    original_op=op
    if operator_factory is not None:
        op=operator_factory(terms,metric_data,V,modal,original_op)
    refine=None
    if accelerated and transient is None:
        from fast_moments import make_refinement
        refine=make_refinement(terms,inverse,op,2e-14 if strict else 2e-12,alignment)
    M=cp.asarray(cell_load_matrix(n,-load_degree) if load_degree<0 else
                 spline_load_matrix(n,load_degree) if load_degree else mass)
    volume_label, volume_matrix = 'native', M
    if volume_reconstruction is not None:
        volume_label, build_matrix = volume_reconstruction
        volume_matrix = cp.asarray(build_matrix(n))
    if transient is not None:
        # Hand the production operator, sampled geometry and load maps to a time integrator.
        return transient(dict(n=n,terms=terms,modal=modal,left=left,X=X,det=det,inv=inv,V=gpuV,
                              mom=mom,volume=volume,face_matrix=M,volume_matrix=volume_matrix))
    out=HERE/'results'/'span_moments'
    if accelerated: out=HERE/'results'/'accelerated_moments'
    if direct_modal: out=out/'direct_modal'
    if load_degree: out=out/(f'cell_spline_{-load_degree}' if load_degree<0 else f'load_spline_{load_degree}')
    if volume_reconstruction is not None: out=out/volume_label
    out.mkdir(parents=True,exist_ok=True)
    if benchmark:
        cp.cuda.get_current_stream().synchronize()
        setup_s=perf_counter()-setup_start
    for field in (fields or (('wave','gaussian') if benchmark else ('linear','wave','gaussian'))):
        if benchmark:
            cp.cuda.get_current_stream().synchronize()
            field_start=perf_counter()
        if field=='linear':
            exact=X[...,0]+2*X[...,1]-X[...,2]
            rhs=cp.zeros_like(det)
            grad=cp.asarray([1.,2.,-1.])
        else:
            f=Field(name=field+'_mms')
            exact,rhs,grad=f.values(X)
        # Reconstruct the sampled mapped loads, then integrate against each test function.
        load=tensor(det*rhs,volume_matrix)
        if load_variants is not None:
            volume_load=load.copy()
        for j in range(3):
            for side,idx in ((-1,0),(1,-1)):
                sl=[slice(None)]*3;sl[j]=idx;sl=tuple(sl)
                area=side*det[sl][...,None]*inv[sl][...,j,:]
                face=(area*(grad if field=='linear' else grad[sl])).sum(axis=-1)
                load[sl]+=M@face@M.T
        variants=load_variants(field,volume_load,load-volume_load) if load_variants else [('native',load)]
        for variant,load in variants:
            correction=load.sum()/volume
            load-=correction*mom
            b=tensor(load,gpuV.T)
            b[0,0,0]=0
            def fp64():
                u=cp.zeros_like(b)
                r=b.copy()
                p=r*inverse
                rz=cp.vdot(r,p)
                bn=cp.linalg.norm(b)
                if float(bn)==0:return u,0
                for it in range(1,101):
                    Ap=original_op(p); Ap[0,0,0]=0
                    step=rz/cp.vdot(p,Ap)
                    u+=step*p;r-=step*Ap
                    if float(cp.linalg.norm(r)/bn)<2e-14:break
                    zvec=inverse*r
                    new=cp.vdot(r,zvec)
                    p=zvec+(new/rz)*p;rz=new
                return u,it
            used_fallback=False
            def iterate():
                nonlocal used_fallback
                if refine is not None:
                    result=refine(b)
                    if result is not None:
                        return result
                    used_fallback=True
                return fp64()

            def measure(solve):
                if benchmark:
                    from gpu_timing import warm_solve
                    return warm_solve(solve)
                return solve(),[]

            load_norm=float(cp.linalg.norm(load))
            def true_residual(u):
                defect=b-original_op(u)
                defect[0,0,0]=0
                defect_norm=float(cp.linalg.norm(tensor(defect,invt)))
                return defect_norm/load_norm if load_norm else defect_norm

            (u,it),samples=measure(iterate)
            residual=true_residual(u)
            if refine is not None and not (residual<=8e-10):
                used_fallback=True
                (u,it),samples=measure(fp64)
                residual=true_residual(u)
            if not residual<=8e-10:
                raise ValueError(('nodal residual',field,n,residual))
            solver='graded refinement' if refine is not None and not used_fallback else 'FP64 PCG'
            pressure=tensor(u,gpuV)
            pressure-=(pressure*mom).sum()/volume
            if benchmark:
                # Match the other drivers' host-resident pressure at the endpoint.
                host_pressure=cp.asnumpy(pressure)
                cp.cuda.get_current_stream().synchronize()
                first_wall=setup_s+perf_counter()-field_start-sum(samples)
                benchmark('BSPF',n,field,host_pressure,dict(setup_inclusive_wall_s=first_wall,shared_setup_s=setup_s,linear_samples_seconds=samples,residual=residual,
                          iterations=it,load_degree=load_degree,metric_degree=degree,direct_modal=direct_modal,
                          volume_reconstruction=volume_label,load_variant=variant,span_origin="midpoint",solver=solver,fp64_fallback=used_fallback),
                          xyz_order=True)
                continue
            exact-=(exact*mom).sum()/volume
            err=pressure-exact
            record=dict(n=n,volume_reconstruction=volume_label,solver=solver,direct_modal=direct_modal,load_degree=load_degree,metric_degree=degree,field=field,iterations=it,physical_volume=float(volume),
                        metric_node_max_error=metric_defect,legendre_tail=tail,residual=residual,
                        compatibility_correction=float(correction),
                        nodal_relative_rms=float(cp.linalg.norm(err)/cp.linalg.norm(exact)),
                        interpolant_relative_l2=float(cp.sqrt(cp.vdot(err,det_mass(err))/cp.vdot(exact,det_mass(exact)))))
            print(record,flush=True)
            (out/f'{n}-{degree}-{field}.json').write_text(json.dumps(record,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':run(*map(int,sys.argv[1:]))
