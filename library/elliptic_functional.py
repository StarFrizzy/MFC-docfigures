"""Functional M of the elliptic construction (MFC, document 3).

The triangle T has angles A, B, C = pi - A - B (radians), its vertices on the
unit circle centred at O. For the vertex A, K_A(lam) is the filled ellipse of
foci B and C whose boundary passes through A' = lam A. With
    d_AB = |lam A - B| = sqrt(lam^2 + 1 - 2 lam cos 2C),
    d_AC = |lam A - C| = sqrt(lam^2 + 1 - 2 lam cos 2B),
its semi-major axis is a = (d_AB + d_AC)/2, its focal half-distance is sin A,
and its area is E_A(lam) = pi a sqrt(a^2 - sin^2 A). The crown is
E_A(lam) - E_A(1), the radial area (lam - 1)|sin 2B|/2, and
    M_A = (lam - 1)|sin 2B| / (2 (E_A(lam) - E_A(1))),
M = M_A + M_B + M_C, the other two by circular permutation A -> B -> C -> A.
"""
import numpy as np


def _area(X, Y, Z, lam):
    """Area of the ellipse of foci the vertices of angles Y, Z, through lam X'.
    X, Y, Z are the angles at the vertex and at the two foci (in this order)."""
    d1 = np.sqrt(lam**2 + 1 - 2 * lam * np.cos(2 * Z))   # |lam X - Y|
    d2 = np.sqrt(lam**2 + 1 - 2 * lam * np.cos(2 * Y))   # |lam X - Z|
    a = (d1 + d2) / 2
    return np.pi * a * np.sqrt(np.maximum(a**2 - np.sin(X)**2, 0.0))


def crown(X, Y, Z, lam):
    """Crown at the vertex of angle X, the next vertices having angles Y, Z."""
    return _area(X, Y, Z, lam) - _area(X, Y, Z, 1.0)


def M_vertex(X, Y, Z, lam):
    """Contribution of the vertex of angle X (next vertex Y, then Z)."""
    return (lam - 1) * np.abs(np.sin(2 * Y)) / (2 * crown(X, Y, Z, lam))


def M(A, B, lam):
    """Value of M for the angles A, B (C = pi - A - B) and lam > 1."""
    A = np.asarray(A, dtype=float); B = np.asarray(B, dtype=float)
    C = np.pi - A - B
    return M_vertex(A, B, C, lam) + M_vertex(B, C, A, lam) + M_vertex(C, A, B, lam)


def in_domain(A, B, tol=1e-12):
    """True on the closed domain A >= 0, B >= 0, A + B <= pi."""
    return (A >= -tol) & (B >= -tol) & (A + B <= np.pi + tol)


def in_study_domain(A, B, tol=1e-12):
    """True on the two Weyl chambers A >= B >= C and A >= C >= B (closed)."""
    C = np.pi - A - B
    return in_domain(A, B, tol) & (A >= B - tol) & (A >= C - tol)
