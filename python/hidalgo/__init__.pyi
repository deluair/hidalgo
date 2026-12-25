from typing import Any, TypedDict

import numpy as np
import numpy.typing as npt

class BundleResult(TypedDict):
    eci: npt.NDArray[np.float64]
    pci: npt.NDArray[np.float64]
    diversity: npt.NDArray[np.float64]
    ubiquity: npt.NDArray[np.float64]
    kept_countries: npt.NDArray[np.int64]
    kept_products: npt.NDArray[np.int64]
    proximity: npt.NDArray[np.float64]
    density: npt.NDArray[np.float64]
    eci_converged: bool
    pci_converged: bool
    eci_residual: float
    pci_residual: float
    eci_eigenvalue: float
    pci_eigenvalue: float


def rca(exports: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
def bundle_from_exports(
    exports: npt.ArrayLike,
    threshold: float = 1.0,
    max_iters: int | np.integer[Any] = 100000,
    tol: float = 1e-12,
) -> BundleResult: ...
def bundle_from_rca(
    rca: npt.ArrayLike,
    threshold: float = 1.0,
    max_iters: int | np.integer[Any] = 100000,
    tol: float = 1e-12,
) -> BundleResult: ...
def bundle_from_m(
    m: npt.ArrayLike,
    max_iters: int | np.integer[Any] = 100000,
    tol: float = 1e-12,
) -> BundleResult: ...
