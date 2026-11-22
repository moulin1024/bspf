"""Experimental cross-mass matrices for volume data sampled on a uniform grid."""
import numpy as np
from numpy.polynomial import legendre as leg
from scipy.special import spherical_jn

from span_moments import mul_coordinate, span_expansions


def shifted_legendre_modes(degree, offset, scale):
    """Columns are P_k(offset + scale*z) in the Legendre basis of z."""
    modes = np.zeros((degree + 1, degree + 1))
    modes[0, 0] = 1
    modes[:2, 1] = offset, scale
    for k in range(1, degree):
        current = modes[:, k:k+1]
        product = offset * current + scale * mul_coordinate(current)
        modes[:, k+1] = ((2*k+1)*product[:, 0] - k*modes[:, k-1])/(k+1)
    return modes


def uniform_volume_matrix(n, degree):
    """Project a local least-squares polynomial of the uniform load samples."""
    if not 1 <= degree < n:
        raise ValueError("volume degree must be positive and smaller than n")
    x = np.linspace(0., 1., n)
    width = min(n, degree + 5)
    # Every window is a translate of this same uniform stencil.
    stencil = np.linspace(-1., 1., width)
    coefficients = np.linalg.pinv(leg.legvander(stencil, degree))
    matrix = np.zeros((n, n))
    for a, b, values, _ in span_expansions(n, 32, x):
        center = (a + b) / 2
        cell = min(n - 2, int(center * (n - 1)))
        start = max(0, min(n - width, cell - (width - 2) // 2))
        window = slice(start, start + width)
        radius = (x[start + width - 1] - x[start]) / 2
        offset = (center - x[start]) / radius - 1
        scale = (b - a) / (2 * radius)
        # Re-expand stencil Legendre modes in the pressure span coordinate.
        modes = shifted_legendre_modes(degree, offset, scale)
        weights = (b - a) / (2 * np.arange(degree + 1) + 1)
        matrix[:, window] += (values[:degree+1].T * weights) @ modes @ coefficients
    return matrix


def fourier_volume_matrix(n, bandwidth):
    """Integrate a local, band-limited continuation of uniform volume samples."""
    if not 0 < bandwidth <= 1:
        raise ValueError("bandwidth must lie in (0, 1]")
    x = np.linspace(0., 1., n)
    width = min(40, n)
    modes = np.arange(1, int(width * bandwidth) + 1)
    frequency = np.pi * modes / width
    angle = np.arange(width)[:, None] * frequency
    design = np.column_stack((np.ones(width), np.cos(angle), np.sin(angle)))
    fit = np.linalg.pinv(design, rcond=1e-10)
    # Preserve a constant exactly despite singular-value truncation.
    fit -= fit.mean(axis=1, keepdims=True)
    fit[0] += 1 / width
    matrix = np.zeros((n, n))
    for a, b, values, _ in span_expansions(n, 32, x):
        center = (a + b) / 2
        cell = min(n - 2, int(center * (n - 1)))
        start = max(0, min(n - width, cell - (width - 2) // 2))
        ell = np.arange(len(values))[:, None]
        phase = frequency * ((center - x[start]) * (n - 1))
        half = frequency * ((b - a) * (n - 1) / 2)
        # Legendre orthogonality cancels the (2*l+1) plane-wave factor.
        moments = (b-a) * (1j**ell) * spherical_jn(ell, half) * np.exp(1j*phase)
        projected = values.T @ moments
        basis = np.column_stack(((b-a)*values[0], projected.real, projected.imag))
        matrix[:, start:start+width] += basis @ fit
    return matrix


def kernel_volume_matrix(n, length):
    """Local Gaussian cardinal interpolation with a degree-six polynomial trend."""
    from scipy.linalg import solve
    if length <= 0 or n < 7:
        raise ValueError("kernel fit requires a positive length and seven or more samples")
    width = min(24, n)
    x = np.linspace(0., 1., n)
    stencil = np.arange(width)
    trend = leg.legvander(2*stencil/(width-1)-1, 6)
    # On a doubled window, periodic images are exponentially small.
    freq = np.pi*np.arange(1, 1+int(np.ceil(9*width/(np.pi*length))))/width
    weights = np.exp(-.5*(length*freq)**2)
    scale = np.sqrt(2*np.pi)*length/(2*width)
    waves = 2*scale*weights*np.exp(-1j*stencil[:, None]*freq)
    kernel = scale + (np.exp(1j*stencil[:, None]*freq) @ waves.T).real
    system = np.block([[kernel, trend], [trend.T, np.zeros((7, 7))]])
    fit = solve(system, np.eye(len(system))[:, :width], assume_a='sym')
    matrix = np.zeros((n, n))
    for a, b, values, _ in span_expansions(n, 32, x):
        center = (a+b)/2
        cell = min(n-2, int(center*(n-1)))
        start = max(0, min(n-width, cell-(width-2)//2))
        t = (center-x[start])*(n-1)
        half = (b-a)*(n-1)/2
        ell = np.arange(len(values))[:, None]
        moments = (b-a)*(1j**ell)*spherical_jn(ell,half*freq)*np.exp(1j*t*freq)
        kernel_terms = scale*(b-a)*values[0, :, None] + ((values.T @ moments) @ waves.T).real
        offset = 2*t/(width-1)-1
        step = 2*half/(width-1)
        poly = shifted_legendre_modes(6, offset, step)
        trend_terms = (values[:7].T*((b-a)/(2*np.arange(7)+1))) @ poly
        matrix[:, start:start+width] += np.column_stack((kernel_terms, trend_terms)) @ fit
    return matrix
