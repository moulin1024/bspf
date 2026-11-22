"""One untimed warm-up followed by three synchronized host wall-clock samples."""
from time import perf_counter

def warm_solve(solve):
    import cupy as cp
    sync=cp.cuda.get_current_stream().synchronize
    solve()
    samples=[]
    for _ in range(3):
        sync()
        start=perf_counter()
        result=solve()
        sync()
        samples.append(perf_counter()-start)
    return result,samples
