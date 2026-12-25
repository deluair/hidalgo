import numbers

import numpy as np

from . import _hidalgo

__all__ = ["bundle_from_exports", "bundle_from_m", "bundle_from_rca", "rca"]


def _f64_2d(a, name: str) -> np.ndarray:
    # The Rust bindings take 2D float64 arrays only; coerce real numeric
    # arrays and nested lists here (zero-copy for 2D float64 input) and raise
    # explicit ValueErrors instead of opaque PyO3 TypeErrors or silent complex
    # / temporal / string coercion.
    arr = np.asarray(a)
    if np.iscomplexobj(arr):
        raise ValueError(f"{name} must be real-valued, got complex dtype {arr.dtype}")
    if arr.dtype.kind in ("M", "m", "S", "U", "V"):
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
    if arr.dtype != np.float64:
        try:
            arr = arr.astype(np.float64, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}") from exc
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got {arr.ndim}D with shape {arr.shape}")
    return arr


def _check_max_iters(max_iters) -> int:
    if isinstance(max_iters, (bool, np.bool_)) or not isinstance(max_iters, (int, np.integer)):
        raise TypeError(f"max_iters must be an integer, got {type(max_iters).__name__}")
    val = int(max_iters)
    if val < 0:
        raise ValueError(f"max_iters must be non-negative, got {val}")
    return val


def _check_float(val, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (numbers.Real, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
    return float(val)


def rca(exports):
    return _hidalgo.rca(_f64_2d(exports, "exports"))


def bundle_from_exports(exports, threshold=1.0, max_iters=100000, tol=1e-12):
    return _hidalgo.bundle_from_exports_py(
        _f64_2d(exports, "exports"),
        _check_float(threshold, "threshold"),
        _check_max_iters(max_iters),
        _check_float(tol, "tol"),
    )


def bundle_from_rca(rca, threshold=1.0, max_iters=100000, tol=1e-12):
    return _hidalgo.bundle_from_rca_py(
        _f64_2d(rca, "rca"),
        _check_float(threshold, "threshold"),
        _check_max_iters(max_iters),
        _check_float(tol, "tol"),
    )


def bundle_from_m(m, max_iters=100000, tol=1e-12):
    return _hidalgo.bundle_from_m_py(
        _f64_2d(m, "m"),
        _check_max_iters(max_iters),
        _check_float(tol, "tol"),
    )
