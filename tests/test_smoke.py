import hidalgo
import numpy as np


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average-tie rank transform (pure NumPy, no SciPy dependency)."""
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(sorted_x):
        j = i + 1
        while j < len(sorted_x) and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def _spearmanr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(_rankdata(a), _rankdata(b))[0, 1])


def test_nested_matrix_bundle():
    c = p = 6
    m = np.zeros((c, p), dtype=np.float64)
    for i in range(c):
        for j in range(i + 1):
            m[i, j] = 1.0
    out = hidalgo.bundle_from_m(m)
    assert out["eci_converged"] and out["pci_converged"]
    eci = out["eci"]
    div = out["diversity"]
    rho = _spearmanr(eci, div)
    assert rho > 0.99
    assert out["proximity"].shape == (p, p)
    assert out["density"].shape == (c, p)
    assert np.allclose(out["proximity"], out["proximity"].T, atol=1e-12)
    assert np.allclose(np.diag(out["proximity"]), 1.0, atol=1e-12)


def test_rca_matches_hand_calc():
    ex = np.array([[10.0, 0.0], [0.0, 10.0]])
    r = hidalgo.rca(ex)
    assert abs(r[0, 0] - 2.0) < 1e-12
    assert abs(r[0, 1]) < 1e-12


def test_bool_int_and_list_inputs_are_coerced_to_float64():
    m = np.tri(6, 6, k=1, dtype=np.float64)
    ref = hidalgo.bundle_from_m(m)
    for x in (m >= 1.0, m.astype(np.int64), m.tolist()):
        out = hidalgo.bundle_from_m(x)
        assert np.array_equal(out["eci"], ref["eci"])
        assert np.array_equal(out["pci"], ref["pci"])
    ex_int = np.array([[10, 0], [0, 10]])
    assert np.array_equal(hidalgo.rca(ex_int), hidalgo.rca(ex_int.astype(np.float64)))
