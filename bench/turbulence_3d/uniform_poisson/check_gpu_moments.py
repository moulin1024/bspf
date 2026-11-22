"""Check the batched GPU modal moment assembly against the original CPU recurrence."""
import sys
import numpy as np
from scipy.linalg import eigh
from span_moments import span_tables,gpu_modal_tables


def check(n):
    flat,_=span_tables(n,0)
    _,modes=eigh(flat[1,1][0],flat[0,0][0])
    modes[:,0]=1/np.sqrt(flat[0,0][0].sum())
    reference,_=span_tables(n,24,modal_basis=modes)
    actual,_=gpu_modal_tables(n,24,modes)
    for pair in reference:
        numerator=np.linalg.norm((actual[pair]-reference[pair]).reshape(25,-1),axis=1)
        scale=np.linalg.norm(reference[pair].reshape(25,-1),axis=1)
        defect=float(np.max(numerator/scale))
        print(n,pair,defect,flush=True)
        if not defect<1e-12:
            raise ValueError('GPU modal moment mismatch')


if __name__=='__main__':
    for n in map(int,sys.argv[1:]):check(n)
