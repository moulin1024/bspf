"""Compare independently normalized pressures on two common physical Gauss rules."""
import argparse
import json
from pathlib import Path

import cupy as cp
import numpy as np
from sweep import gauss,coords,BOX,transform,save
from gauge import interpolation


def run(paths,out):
    cases={}
    for path in paths:
        for case in path.glob('*/*/case.json'):
            meta=json.loads(case.read_text());folder=case.parent
            u=np.load(folder/'pressure.npy')
            if 'gauge_rule' not in meta:
                save(folder,u,meta)
                u=np.load(folder/'pressure.npy')
            if (meta['method'],meta['n']) in cases:raise ValueError(f'Duplicate case: {folder}')
            cases[meta['method'],meta['n']]=(meta,cp.asarray(u),folder)
    refs=sorted(key for key in cases if key[0]=='Reference')
    fields={v[0].get('field','vortex_pressure') for v in cases.values()}
    if len(fields)!=1:raise ValueError(f'Expected one pressure field, got {fields}')
    field=fields.pop()
    mixed=field!='vortex_pressure'
    if mixed:
        from mixed import Field
        manufactured=Field(name=field)
        expected={(m,n) for m in ['BSPF','Chebyshev','MFEM','nekRS','FC-Gram'] for n in [17,33,65,129]}
        if set(cases)!=expected:raise ValueError(f'Missing {field} cases: {expected-set(cases)}')
    elif len(refs)<2:raise ValueError('Need two refined references')
    results=[]
    for q in (18,24):
        z,w=gauss(q,16);zdevice=cp.asarray(z);weights=cp.empty((len(z),)*3)
        if mixed:exact=cp.empty_like(weights)
        for a in range(0,len(z),8):
            sl=slice(a,a+8)
            X,_,det=BOX.map(coords(zdevice,zdevice,zdevice[sl],cp),cp)
            if mixed:exact[sl]=manufactured.values(X)[0]
            weights[sl]=det*cp.asarray(w[sl,None,None]*w[None,:,None]*w[None,None,:])
        def evaluate(key):
            meta,u,_=cases[key]
            b=cp.asarray(interpolation(meta,z))
            return transform(u,b,b,b,cp)
        if not mixed:exact=evaluate(refs[-1])
        vol=float(weights.sum());norm2=float((weights*exact**2).sum())
        for key,(meta,u,folder) in cases.items():
            h=evaluate(key)
            error=float(cp.sqrt((weights*(h-exact)**2).sum()/norm2))
            mean=float((weights*h).sum()/vol)
            results.append(dict(**meta,q=q,mean=mean,relative_l2=error,job=folder.parents[1].name))
            if mixed:results[-1]['exact_mean']=float((weights*exact).sum()/vol)
    out.mkdir(parents=True,exist_ok=True)
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    for r in results:
        if r['q']==24:print(r['method'],r['n'],r['relative_l2'],r['mean'],flush=True)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path);parser.add_argument('jobs',nargs='+',type=Path)
    args=parser.parse_args();run(args.jobs,args.out)
