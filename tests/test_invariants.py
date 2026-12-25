"""Data-independent mathematical invariant and NumPy-parity regression tests."""

import hidalgo
import numpy as np
import pytest


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _numpy_reference(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Dense NumPy reference for ECI, PCI, lambda2, proximity, and density."""
    kc = m.sum(axis=1)
    kp = m.sum(axis=0)
    keep_c = kc > 0
    keep_p = kp > 0
    mk = m[keep_c][:, keep_p]
    kck = kc[keep_c]
    kpp = kp[keep_p]

    # Symmetric similar operators (real eigenvalues guaranteed)
    inv_sqrt_c = 1.0 / np.sqrt(kck)
    inv_sqrt_p = 1.0 / np.sqrt(kpp)
    x = (mk * inv_sqrt_c[:, None]) * inv_sqrt_p[None, :]

    wc, vc = np.linalg.eigh(x @ x.T)
    idx_c = np.argsort(wc)[::-1]
    lambda2 = float(wc[idx_c[1]])
    raw_eci = vc[:, idx_c[1]] * inv_sqrt_c
    eci = (raw_eci - raw_eci.mean()) / raw_eci.std()

    wp, vp = np.linalg.eigh(x.T @ x)
    idx_p = np.argsort(wp)[::-1]
    raw_pci = vp[:, idx_p[1]] * inv_sqrt_p
    pci = (raw_pci - raw_pci.mean()) / raw_pci.std()

    # Joint orientation: one anchor, the other side follows by ECI/PCI duality.
    tie = 1e-12
    c_div = _corr(eci, kck)
    p_ubiq = _corr(pci, kpp)
    if abs(c_div) > tie:
        if c_div < 0:
            eci = -eci
        dual = _corr(pci, (mk.T @ eci) / kpp)
        if dual < -tie or (abs(dual) <= tie and p_ubiq > 0):
            pci = -pci
    elif abs(p_ubiq) > tie:
        if p_ubiq > 0:
            pci = -pci
        if _corr(eci, (mk @ pci) / kck) < -tie:
            eci = -eci
    elif _corr(pci, (mk.T @ eci) / kpp) < -tie:
        pci = -pci

    co = m.T @ m
    denom = np.maximum.outer(kp, kp)
    phi = np.divide(co, denom, out=np.zeros_like(co), where=denom > 0)
    phi_sum = phi.sum(axis=0)
    dens = np.divide(m @ phi, phi_sum[None, :], out=np.zeros_like(m), where=phi_sum[None, :] > 0)
    return eci, pci, lambda2, phi, dens


def test_numpy_eigh_parity_across_random_and_structured_matrices():
    rng = np.random.default_rng(20261224)
    cases = [
        # Paired-country connected matrix (regression for [1,-1,1,-1] init bug)
        np.array([
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
        ]),
        # 6-country block-symmetric chain (regression for converging to lambda4)
        np.array([
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        ]),
        # Uniform ubiquity (PCI sign tie-breaker via average exporter ECI)
        np.array([
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        ]),
        # Nested 8x12 rectangular matrix
        np.tri(8, 12, k=2, dtype=np.float64),
        # Tall matrix (more countries than products)
        np.tri(12, 7, k=0, dtype=np.float64),
    ]
    # Add 10 diverse random trade-like matrices with nested propensity
    for shape in [(10, 25), (15, 40), (20, 12), (25, 60), (12, 12)]:
        c, p = shape
        for prob_scale in (0.35, 0.55):
            # Mildly nested capability probabilities so lambda2 > lambda3 cleanly
            cap_c = np.linspace(0.2, 0.85, c)[:, None]
            cap_p = np.linspace(0.85, 0.2, p)[None, :]
            m = (rng.random((c, p)) < np.clip(cap_c * cap_p / 0.5 * prob_scale, 0.05, 0.95)).astype(
                np.float64
            )
            # Ensure >= 3 non-zero rows and cols
            m[:3, 0] = 1.0
            m[0, :3] = 1.0
            cases.append(m)

    for idx, m in enumerate(cases):
        out = hidalgo.bundle_from_m(m, max_iters=100_000, tol=1e-13)
        assert out["eci_converged"], f"case {idx}: ECI did not converge"
        assert out["pci_converged"], f"case {idx}: PCI did not converge"
        assert out["eci_residual"] < 1e-13
        assert out["pci_residual"] < 1e-13

        ref_eci, ref_pci, ref_l2, ref_phi, ref_dens = _numpy_reference(m)
        assert np.isclose(out["eci_eigenvalue"], ref_l2, atol=1e-12), f"case {idx}: ECI lambda2"
        assert np.isclose(out["pci_eigenvalue"], ref_l2, atol=1e-12), f"case {idx}: PCI lambda2"
        assert np.isclose(out["eci_eigenvalue"], out["pci_eigenvalue"], atol=1e-12)

        assert np.allclose(out["eci"], ref_eci, atol=1e-9), f"case {idx}: ECI mismatch"
        assert np.allclose(out["pci"], ref_pci, atol=1e-9), f"case {idx}: PCI mismatch"
        assert np.allclose(out["proximity"], ref_phi, atol=1e-12), f"case {idx}: proximity mismatch"
        assert np.allclose(out["density"], ref_dens, atol=1e-12), f"case {idx}: density mismatch"


def test_eci_pci_sign_duality_on_random_matrices():
    """ECI tracks diversity and PCI is the (positively collinear) mean ECI of
    its exporters, even where PCI then correlates positively with ubiquity."""
    rng = np.random.default_rng(20261225)
    checked = 0
    conflicts = 0
    for _ in range(300):
        c, p = rng.integers(4, 10, size=2)
        m = (rng.random((c, p)) < rng.uniform(0.2, 0.7)).astype(np.float64)
        try:
            out = hidalgo.bundle_from_m(m, max_iters=5_000, tol=1e-11)
        except ValueError:
            continue
        if not (out["eci_converged"] and out["pci_converged"]):
            continue
        mk = m[out["kept_countries"]][:, out["kept_products"]]
        kp = mk.sum(axis=0)
        r = _corr(out["pci"], (mk.T @ out["eci"]) / kp)
        if abs(r) < 1.0 - 1e-6:
            continue  # near-degenerate lambda2: dual direction not unique
        assert r > 0.0, f"PCI anti-collinear with its ECI dual:\n{m}"
        assert _corr(out["eci"], out["diversity"]) >= -1e-12
        conflicts += _corr(out["pci"], kp) > 0
        checked += 1
    assert checked > 150
    # The sample must contain cases where the independent ubiquity rule would
    # have flipped PCI, otherwise this test does not exercise the fix.
    assert conflicts > 0


def test_rca_scale_invariance_and_weighted_identities():
    rng = np.random.default_rng(42)
    ex = rng.exponential(scale=100.0, size=(12, 30))
    ex[rng.random(ex.shape) < 0.3] = 0.0
    # Inject a zero-export country and an unexported product
    ex[3, :] = 0.0
    ex[:, 7] = 0.0

    r = hidalgo.rca(ex)
    r_scaled = hidalgo.rca(ex * 1e6)
    assert np.allclose(r, r_scaled, atol=1e-12)
    assert np.all(r[3, :] == 0.0)
    assert np.all(r[:, 7] == 0.0)
    assert np.all(np.isfinite(r)) and np.all(r >= 0.0)

    total = ex.sum()
    c_share = ex.sum(axis=1) / total
    p_share = ex.sum(axis=0) / total
    # Every active country's product-share-weighted average RCA equals 1.0
    for i in range(ex.shape[0]):
        if c_share[i] > 0:
            assert np.isclose(np.dot(p_share, r[i, :]), 1.0, atol=1e-12)
    # Every active product's country-share-weighted average RCA equals 1.0
    for j in range(ex.shape[1]):
        if p_share[j] > 0:
            assert np.isclose(np.dot(c_share, r[:, j]), 1.0, atol=1e-12)


def test_bundle_from_exports_and_rca_threshold_and_nonfinite_rca():
    ex = np.array([
        [100.0, 80.0, 60.0, 10.0, 0.0],
        [90.0, 70.0, 5.0, 0.0, 0.0],
        [50.0, 5.0, 5.0, 90.0, 80.0],
        [0.0, 0.0, 10.0, 80.0, 100.0],
        [10.0, 60.0, 70.0, 0.0, 5.0],
    ])
    b_exp = hidalgo.bundle_from_exports(ex, threshold=1.0)
    r = hidalgo.rca(ex)
    b_rca = hidalgo.bundle_from_rca(r, threshold=1.0)
    assert np.allclose(b_exp["eci"], b_rca["eci"], atol=1e-13)
    assert np.allclose(b_exp["pci"], b_rca["pci"], atol=1e-13)

    # NaN, +Inf, -Inf in precomputed RCA map to 0 (no comparative advantage)
    r_dirty = r.copy()
    r_clean = r.copy()
    r_dirty[0, 4] = np.nan
    r_dirty[1, 3] = np.inf
    r_dirty[1, 4] = -np.inf
    r_clean[0, 4] = 0.0
    r_clean[1, 3] = 0.0
    r_clean[1, 4] = 0.0
    b_dirty = hidalgo.bundle_from_rca(r_dirty, threshold=1.0)
    b_clean = hidalgo.bundle_from_rca(r_clean, threshold=1.0)
    assert np.array_equal(b_dirty["diversity"], b_clean["diversity"])
    assert np.allclose(b_dirty["eci"], b_clean["eci"], atol=1e-13)


def test_zero_row_col_embedding_and_permutation_and_memory_layout():
    base = np.array([
        [1.0, 1.0, 1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0, 0.0, 1.0],
    ])
    out_base = hidalgo.bundle_from_m(base)

    # Embed zero country and zero product
    padded = np.zeros((7, 7), dtype=np.float64)
    padded[1:6, 1:6] = base
    out_pad = hidalgo.bundle_from_m(padded)
    assert np.array_equal(out_pad["kept_countries"], np.array([1, 2, 3, 4, 5]))
    assert np.array_equal(out_pad["kept_products"], np.array([1, 2, 3, 4, 5]))
    assert np.allclose(out_pad["eci"], out_base["eci"], atol=1e-12)
    assert np.allclose(out_pad["pci"], out_base["pci"], atol=1e-12)
    assert np.all(out_pad["proximity"][0, :] == 0.0)
    assert np.all(out_pad["proximity"][:, 0] == 0.0)
    assert np.all(out_pad["density"][0, :] == 0.0)
    assert np.all(out_pad["density"][:, 0] == 0.0)

    # Fortran-order and strided slice produce identical output
    out_f = hidalgo.bundle_from_m(np.asfortranarray(base))
    assert np.allclose(out_f["eci"], out_base["eci"], atol=1e-14)
    assert np.allclose(out_f["pci"], out_base["pci"], atol=1e-14)
    strided = np.zeros((10, 10), dtype=np.float64)
    strided[::2, ::2] = base
    out_s = hidalgo.bundle_from_m(strided[::2, ::2])
    assert np.allclose(out_s["eci"], out_base["eci"], atol=1e-14)
    assert np.allclose(out_s["pci"], out_base["pci"], atol=1e-14)

    # Row/col permutation invariance
    rp = np.array([3, 0, 4, 1, 2])
    cp = np.array([2, 4, 0, 3, 1])
    out_perm = hidalgo.bundle_from_m(base[np.ix_(rp, cp)])
    assert np.allclose(out_perm["eci"], out_base["eci"][rp], atol=1e-11)
    assert np.allclose(out_perm["pci"], out_base["pci"][cp], atol=1e-11)
    assert np.allclose(out_perm["proximity"], out_base["proximity"][np.ix_(cp, cp)], atol=1e-12)
    assert np.allclose(out_perm["density"], out_base["density"][np.ix_(rp, cp)], atol=1e-12)


def test_validation_and_undefined_complexity_raise_value_error():
    valid_m = np.tri(5, 5, dtype=np.float64)

    # Rank-1 all-ones matrix: complexity undefined
    with pytest.raises(ValueError, match="complexity undefined"):
        hidalgo.bundle_from_m(np.ones((5, 5), dtype=np.float64))

    # Fewer than 3 diversified countries / 3 exported products
    with pytest.raises(ValueError, match="complexity undefined"):
        hidalgo.bundle_from_m(np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="complexity undefined"):
        hidalgo.bundle_from_m(np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]))

    # Non-binary / negative / NaN M rejected
    bad_m = valid_m.copy()
    bad_m[0, 0] = 2.0
    with pytest.raises(ValueError, match="binary"):
        hidalgo.bundle_from_m(bad_m)
    bad_m[0, 0] = -1.0
    with pytest.raises(ValueError, match="binary"):
        hidalgo.bundle_from_m(bad_m)
    bad_m[0, 0] = np.nan
    with pytest.raises(ValueError, match="binary"):
        hidalgo.bundle_from_m(bad_m)

    # Negative / NaN / Inf exports rejected
    for bad_val in (-1.0, np.nan, np.inf, -np.inf):
        ex = np.array([[10.0, bad_val], [5.0, 5.0]])
        with pytest.raises(ValueError, match="finite and non-negative"):
            hidalgo.rca(ex)
        with pytest.raises(ValueError, match="finite and non-negative"):
            hidalgo.bundle_from_exports(ex)

    # Invalid tol / threshold rejected
    for bad_tol in (0.0, -1e-6, np.nan, np.inf):
        with pytest.raises(ValueError, match="tol"):
            hidalgo.bundle_from_m(valid_m, tol=bad_tol)
    for bad_thresh in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="threshold"):
            hidalgo.bundle_from_rca(valid_m, threshold=bad_thresh)


def test_deterministic_reproducibility():
    m = np.tri(10, 15, k=2, dtype=np.float64)
    a = hidalgo.bundle_from_m(m)
    b = hidalgo.bundle_from_m(m)
    for key in ("eci", "pci", "proximity", "density"):
        assert np.array_equal(a[key], b[key])
