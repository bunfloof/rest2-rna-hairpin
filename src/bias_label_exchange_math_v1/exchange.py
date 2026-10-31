"""Pure bias-label exchange arithmetic; no simulation or random-number adapter.

Assumptions: common temperature, pressure, physical Hamiltonian and constraints;
stationary label-dependent biases; symmetric proposal of a pair of resident
replicas. Resident coordinates, velocities and boxes do not move. Every
label-dependent bias must be included in each energy argument.
"""
from fractions import Fraction
from numbers import Integral, Real
import math


def _finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(name + ' must be a real number')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(name + ' must be finite')
    return value


def log_acceptance(beta, e_i_x_i, e_j_x_i, e_i_x_j, e_j_x_j):
    """Return log(min(1, exp(-beta * (new_bias_sum - old_bias_sum)))).

    The four arguments are named explicitly: label i is currently on resident
    configuration x_i, label j on x_j. The energy matrix has labels as rows and
    configurations as columns: [[e_i_x_i, e_i_x_j], [e_j_x_i, e_j_x_j]].
    beta and energies must use reciprocal units (e.g. mol/kJ and kJ/mol).

    Exact rational arithmetic on the supplied finite binary floats prevents
    overflow or cancellation in the four-energy difference. Only the final
    nonpositive log probability is rounded to float; values beyond its range
    return -inf. A nonsymmetric proposal needs a Hastings correction and is
    outside this function's contract.
    """
    beta = _finite_real(beta, 'beta')
    if beta <= 0:
        raise ValueError('beta must be positive')
    energies = [_finite_real(v, n) for v, n in zip(
        (e_i_x_i, e_j_x_i, e_i_x_j, e_j_x_j),
        ('e_i_x_i', 'e_j_x_i', 'e_i_x_j', 'e_j_x_j'))]
    ii, ji, ij, jj = map(Fraction.from_float, energies)
    gain = Fraction.from_float(beta) * (ii + jj - ji - ij)
    if gain >= 0:
        return 0.0
    try:
        return float(gain)
    except OverflowError:
        return -math.inf


def acceptance_probability(beta, e_i_x_i, e_j_x_i, e_i_x_j, e_j_x_j):
    """Probability in [0,1]; severe underflow gives zero without overflow."""
    return math.exp(log_acceptance(beta, e_i_x_i, e_j_x_i, e_i_x_j, e_j_x_j))


def swapped_labels(labels, replica_i, replica_j):
    """Return a new permutation of integer labels 0..R-1; mutate no input."""
    labels = tuple(labels)
    if len(labels) < 2 or any(isinstance(x, bool) or not isinstance(x, Integral) for x in labels):
        raise ValueError('At least two integer labels are required')
    if set(labels) != set(range(len(labels))):
        raise ValueError('Labels must be a complete permutation of 0..R-1')
    for index in (replica_i, replica_j):
        if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(labels):
            raise ValueError('Replica index outside the label permutation')
    if replica_i == replica_j:
        raise ValueError('Self exchange is invalid')
    out = list(labels)
    out[replica_i], out[replica_j] = out[replica_j], out[replica_i]
    return tuple(out)
