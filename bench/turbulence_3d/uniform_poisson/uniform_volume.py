"""Compare uniform volume reconstructions on the two pressure MMS fields."""
import argparse
from functools import partial

import five_gpu
from poisson_moments import run
from span_moments import cell_load_matrix, spline_load_matrix
from volume_reconstructions import fourier_volume_matrix, kernel_volume_matrix, uniform_volume_matrix


def candidates(family):
    if family == 'local':
        yield 'native', None
        for degree in (16, 20):
            yield f'local_{degree}', partial(uniform_volume_matrix, degree=degree)
    elif family == 'cells':
        for degree in (5, 7, 9):
            yield f'cell19_endpoint_{degree}', partial(cell_load_matrix, degree=19, endpoint_degree=degree)
    elif family == 'order':
        for degree in (5, 7, 11):
            yield f'spline_{degree}', partial(spline_load_matrix, degree=degree)
    elif family == 'spline':
        for count in (7, 9, 11):
            yield f'spline11_endpoint_{count}', partial(spline_load_matrix, degree=11, endpoint_points=count)
    elif family == 'fourier':
        for band in (.65, .85, 1.):
            yield f'fourier_{band}', partial(fourier_volume_matrix, bandwidth=band)
    elif family == 'kernel':
        for length in (1.2, 1.5, 1.8):
            yield f'kernel_{length}', partial(kernel_volume_matrix, length=length)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n', type=int)
    group = parser.add_mutually_exclusive_group()
    for family in ('cells', 'spline', 'fourier', 'kernel', 'order'):
        group.add_argument('--'+family, dest='family', action='store_const', const=family)
    args = parser.parse_args()
    for label, builder in candidates(args.family or 'local'):
        five_gpu.OUT = five_gpu.HERE/'results'/'uniform_volume'/label
        run(args.n, benchmark=five_gpu.record,
            volume_reconstruction=(label, builder) if builder else None)
