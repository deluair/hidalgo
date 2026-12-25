import numpy as np

from . import _hidalgo

__all__ = ["bundle_from_exports", "bundle_from_m", "bundle_from_rca", "rca"]


def _f64(a):
    # The Rust bindings take float64 only; coerce bool/int arrays and nested
    # lists here (zero-copy for float64 input) instead of raising TypeError.
    return np.asarray(a, dtype=np.float64)


def rca(exports):
    return _hidalgo.rca(_f64(exports))


def bundle_from_exports(exports, threshold=1.0, max_iters=100000, tol=1e-12):
    return _hidalgo.bundle_from_exports_py(_f64(exports), threshold, max_iters, tol)


def bundle_from_rca(rca, threshold=1.0, max_iters=100000, tol=1e-12):
    return _hidalgo.bundle_from_rca_py(_f64(rca), threshold, max_iters, tol)


def bundle_from_m(m, max_iters=100000, tol=1e-12):
    return _hidalgo.bundle_from_m_py(_f64(m), max_iters, tol)
