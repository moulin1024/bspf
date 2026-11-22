"""Run a selected resolution with the optimized uniform-node Poisson solver."""
import sys
import five_gpu
from poisson_moments import run


if __name__=='__main__':
    five_gpu.OUT=five_gpu.OUT.parent/'optimized_degree9'/'accelerated'
    for n in map(int,sys.argv[1:]):
        run(n,benchmark=five_gpu.record)
