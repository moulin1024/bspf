"""Manufactured pressure and separated Poisson load for r=1+s, theta=t."""
import numpy as np


def pressure(s, t):
    return np.sin(np.pi * s) * np.sin(2 * np.pi * t)


def radial_source(s, math):
    r = 1 + s
    return (math.pi**2 * (1 + 4 / r**2) * math.sin(math.pi * s)
            - math.pi * math.cos(math.pi * s) / r)


def angular_factor(t, math):
    return math.sin(2 * math.pi * t)
