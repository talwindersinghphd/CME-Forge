"""Local outline steps that account for the volume certificate while solving."""
import numpy as np
from scipy.optimize import minimize

from .deform_fit import CancelledFit
from .deformation import SAFETY_LIMIT


def certificate_steps(residual, jacobian, deformation, trust, cancelled=None, coefficient_bound=None):
    """Yield control vectors for independent exact scoring by the caller.

    Penalizing the active derivative bound lets unused controls release slack.
    Radially shrinking an unconstrained step alone can stall: it also undoes
    useful parts of the incumbent shape. This solves the same local outline
    model with a differentiable active certificate branch. No surrogate score
    or penalty replaces the exact outline objective or the volume check.
    """
    center = deformation.vector()
    r, J = np.asarray(residual, dtype=float), np.asarray(jacobian, dtype=float)
    if J.shape != (len(r), len(center)):
        raise ValueError('Certificate steps need one Jacobian column per free control component.')
    bound = (max(1., float(np.max(np.abs(center)))+.02)
             if coefficient_bound is None else coefficient_bound)
    bounds = list(zip(np.maximum(-bound, center-trust), np.minimum(bound, center+trust)))
    candidate = center.copy()
    for penalty in (100., 1000., 10000.):
        def objective(x):
            if cancelled is not None and cancelled.is_set():
                raise CancelledFit()
            local_residual = r+J @ (x-center)
            value, gradient = deformation.with_vector(x).derivative_bound_gradient()
            excess = max(0., value-(SAFETY_LIMIT-.0002))
            cost = local_residual @ local_residual+penalty*excess**2
            derivative = 2*(J.T @ local_residual)+2*penalty*excess*gradient
            return float(cost), derivative
        result = minimize(objective, candidate, method='L-BFGS-B', jac=True, bounds=bounds,
                          options=dict(maxiter=180, ftol=1e-11, gtol=1e-6, maxls=25, maxcor=20))
        candidate = result.x
        if np.isfinite(candidate).all():
            yield candidate.copy()
