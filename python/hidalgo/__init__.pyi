from typing import TypedDict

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


def rca(exports: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
def bundle_from_exports(
    exports: npt.NDArray[np.float64],
    threshold: float = 1.0,
    max_iters: int = 100000,
    tol: float = 1e-12,
) -> BundleResult: ...
def bundle_from_rca(
    rca: npt.NDArray[np.float64],
    threshold: float = 1.0,
    max_iters: int = 100000,
    tol: float = 1e-12,
) -> BundleResult: ...
def bundle_from_m(
    m: npt.NDArray[np.float64],
    max_iters: int = 100000,
    tol: float = 1e-12,
) -> BundleResult: ...
