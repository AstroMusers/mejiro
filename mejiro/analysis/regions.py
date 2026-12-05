import numpy as np
from tdpy.numerics import quadrature_pair


def annular_mask(dimx, dimy, center, r_in, r_out):
    Y, X = np.ogrid[:dimx, :dimy]
    distance_from_center = quadrature_pair(X - center[0], Y - center[1])

    return (r_in <= distance_from_center) & \
        (distance_from_center <= r_out)
