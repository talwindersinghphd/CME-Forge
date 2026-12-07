"""Damped local least-squares directions with checked mixed precision.

The smaller of J J.T and J.T J supplies one regularized spectral solve for all
damping values. Float64 residual corrections recover accuracy lost in the
float32 Gram matrix. Failure of that check uses the direct SVD instead.
"""
import numpy as np
from scipy.linalg import eigh, svd, LinAlgError
from scipy.linalg.blas import ssyrk

DAMPING = (1e-4, .01, .1, 1.)


def _gram_directions(r, J):
    # An exact power-of-two rescaling prevents overflow in the Gram product
    # without introducing an additional rounding of the float32 input model.
    exponent = int(np.frexp(np.max(np.abs(J)))[1])
    A = np.ldexp(J, -exponent)
    b = np.ldexp(r.astype(float), -exponent)
    dual = A.shape[0] < A.shape[1]
    gram = ssyrk(1., np.asfortranarray(A), trans=0 if dual else 1, lower=1)
    values, U = eigh(gram, lower=True, overwrite_a=True,
                     check_finite=False, driver='evd')
    largest = float(values[-1])
    if not np.isfinite(largest) or largest <= 0:
        raise FloatingPointError('No reliable regularized Gram spectrum.')
    if np.ldexp(np.sqrt(largest), exponent) < 1e-12:
        return []
    # Clipping supplies a positive preconditioner. Residual checks below use
    # the original J, not this approximate Gram matrix.
    damping = largest*np.asarray(DAMPING)
    denominator = (np.maximum(values, 0)[:, None]+damping[None, :]).astype(np.float32)

    def solve(rhs):
        return (U @ ((U.T @ rhs.astype(np.float32))/denominator)).astype(float)

    A = A.astype(float)
    if dual:
        rhs = np.broadcast_to(b[:, None], (len(b), len(DAMPING)))
    else:
        rhs = np.broadcast_to(-(A.T @ b)[:, None], (J.shape[1], len(DAMPING)))

    def apply(x):
        return (A @ (A.T @ x) if dual else A.T @ (A @ x))+damping[None, :]*x

    x = solve(rhs)
    # Damping bounds the regularized condition number at about 10,001. Three
    # corrections are matrix/vector products, not new factorizations.
    for _ in range(3):
        x += solve(rhs-apply(x))
    relative = (np.linalg.norm(rhs-apply(x), axis=0) /
                np.maximum(np.linalg.norm(rhs, axis=0), np.finfo(float).tiny))
    if not np.isfinite(x).all() or not np.isfinite(relative).all() or np.max(relative) > 1e-7:
        raise FloatingPointError('Mixed-precision step failed its float64 residual check.')
    delta = -A.T @ x if dual else x
    return [column.copy() for column in delta.T]


def local_steps(residual, jacobian):
    """Return residual, J, four float64 directions, and factorization dtype.

    A checked Gram solve handles larger models. Direct SVD handles small models
    or supplies a fallback, followed by float64 SVD on numerical failure.
    """
    for dtype in (np.float32, np.float64):
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            r, J = np.asarray(residual, dtype=dtype), np.asarray(jacobian, dtype=dtype)
            if not np.isfinite(r).all() or not np.isfinite(J).all():
                continue
            if dtype == np.float32 and min(J.shape) >= 32:
                try:
                    directions = _gram_directions(r, J)
                    if all(np.isfinite(v).all() for v in directions):
                        return r, J, directions, 'float32'
                except (LinAlgError, FloatingPointError):
                    pass
            try:
                U, s, V = svd(J, full_matrices=False, check_finite=False,
                              lapack_driver='gesdd' if dtype == np.float32 else 'gesvd')
            except LinAlgError:
                continue
            if not len(s) or s[0] < 1e-12:
                return r, J, [], np.dtype(dtype).name
            normalized, projected = s/s[0], (U.T @ r)/s[0]
            directions = [-(V.T @ ((normalized/(normalized*normalized+d))*projected)) for d in DAMPING]
            if all(np.isfinite(v).all() for v in directions):
                return r, J, [v.astype(float) for v in directions], np.dtype(dtype).name
    raise ValueError('No finite damped outline step in float32 or float64.')
