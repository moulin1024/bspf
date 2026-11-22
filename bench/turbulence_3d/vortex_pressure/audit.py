"""Compare independently normalized pressures on two common physical Gauss rules."""
import argparse
import json
from pathlib import Path

import cupy as cp
import numpy as np
from sweep import gauss,coords,BOX,transform,save
from gauge import interpolation


def run(paths,out,matched=False):
    cases={}
    for path in paths:
        for case in path.glob('*/*/case.json'):
            meta=json.loads(case.read_text());folder=case.parent
            if 'gauge_rule' not in meta:
                save(folder,np.load(folder/'pressure.npy'),meta)
            if (meta['method'],meta['n']) in cases:raise ValueError(f'Duplicate case: {folder}')
            cases[meta['method'],meta['n']]=(meta,folder)
    refs=sorted(key for key in cases if key[0]=='Reference')
    fields={v[0].get('field','vortex_pressure') for v in cases.values()}
    if len(fields)!=1:raise ValueError(f'Expected one pressure field, got {fields}')
    field=fields.pop()
    mixed=field!='vortex_pressure'
    if mixed:
        from mixed import Field
        manufactured=Field(name=field)
        expected={(m,n) for m in ['BSPF','Chebyshev','MFEM','nekRS','FC-Gram'] for n in (range(17,258,8) if matched else [17,33,65,129])}
        if set(cases)!=expected:raise ValueError(f'Missing {field} cases: {expected-set(cases)}')
    elif len(refs)<2:raise ValueError('Need two refined references')
    results=[]
    for n in (range(17,258,8) if matched else [None]):
        for q in (18,24):
            # Align the independent integration grid with every degree-eight element.
            # Keep the original common rule where its 16 panels already align.
            panels=16 if n is None or 16%((n-1)//8)==0 else (n-1)//8
            order=max(2*q//3,(16*q+panels-1)//panels)
            z,w=gauss(order,panels);zdevice=cp.asarray(z);weights=cp.empty((len(z),)*3)
            if mixed:exact=cp.empty_like(weights)
            for a in range(0,len(z),8):
                sl=slice(a,a+8)
                X,_,det=BOX.map(coords(zdevice,zdevice,zdevice[sl],cp),cp)
                if mixed:exact[sl]=manufactured.values(X)[0]
                weights[sl]=det*cp.asarray(w[sl,None,None]*w[None,:,None]*w[None,None,:])
            def evaluate(key):
                meta,folder=cases[key]
                u=cp.asarray(np.load(folder/'pressure.npy'))
                b=cp.asarray(interpolation(meta,z))
                return transform(u,b,b,b,cp)
            if not mixed:exact=evaluate(refs[-1])
            vol=float(weights.sum());norm2=float((weights*exact**2).sum())
            if mixed:exact_mean=float((weights*exact).sum()/vol)
            for key,(meta,folder) in cases.items():
                if n is not None and key[1]!=n:continue
                h=evaluate(key)
                error=float(cp.sqrt((weights*(h-exact)**2).sum()/norm2))
                mean=float((weights*h).sum()/vol)
                results.append(dict(**meta,q=q,audit_panels=panels,audit_order=order,mean=mean,relative_l2=error))
                if matched:results[-1]['campaign']=folder.parents[2].name
                else:results[-1]['job']=folder.parents[1].name
                if mixed:results[-1]['exact_mean']=exact_mean
        if matched:print(f'Audited {field} at N={n}',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    for r in results:
        if r['q']==24:print(r['method'],r['n'],r['relative_l2'],r['mean'],flush=True)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path);parser.add_argument('jobs',nargs='+',type=Path)
    parser.add_argument('--matched',action='store_true',help='Require all 31 matched grids per solver')
    args=parser.parse_args();run(args.jobs,args.out,args.matched)
