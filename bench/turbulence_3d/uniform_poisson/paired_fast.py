"""Measure original BSPF, accelerated BSPF and Chebyshev on one GPU per grid."""
import os
import socket
import sys

import cupy as cp
import five_gpu
from poisson_moments import run


def measure(n, both_optimized=False):
    output=five_gpu.HERE/'results'/'optimized_degree9'/'paired'
    labels=['original','accelerated','chebyshev']
    if both_optimized:
        output=output.parent/'paired_chebyshev'
        labels=['chebyshev','fast_chebyshev','accelerated']
    offset=((n-33)//8)%len(labels)
    order=labels[offset:]+labels[:offset]
    audit=five_gpu.record
    for position,label in enumerate(order):
        cp.cuda.get_current_stream().synchronize()
        cp.get_default_memory_pool().free_all_blocks()
        five_gpu.OUT=output/label
        def record(method,size,field,u,info,**kwargs):
            info.update(node=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID'),
                        device=os.environ.get('CUDA_VISIBLE_DEVICES'),order=position)
            audit(method,size,field,u,info,**kwargs)
        if label=='fast_chebyshev':
            from chebyshev_moments import run as fast_chebyshev
            fast_chebyshev(n,record)
        elif label=='chebyshev':
            five_gpu.record=record
            try:
                five_gpu.run('Chebyshev',n,None)
            finally:
                five_gpu.record=audit
        else:
            run(n,benchmark=record,accelerated=label=='accelerated')


if __name__=='__main__':
    measure(int(sys.argv[1]), '--both-optimized' in sys.argv[2:])
