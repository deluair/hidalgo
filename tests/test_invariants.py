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


def test_rca_extreme_scale_invariance_and_wide_dynamic_range():
    # Near f64::MAX (sums would overflow without power-of-two rescaling) and subnormals
    for scale in (1e308, 1e-320):
        ex = np.array([[scale, 0.0], [0.0, scale]], dtype=np.float64)
        r = hidalgo.rca(ex)
        assert np.allclose(r, [[2.0, 0.0], [0.0, 2.0]], atol=1e-12)

    # 350 orders of magnitude span: product_tot / total underflows to 0, true RCA is 2.0
    for big, small in ((1e150, 1e-200), (1e200, 1e-150)):
        ex = np.array([[big, small], [big, 0.0]], dtype=np.float64)
        r = hidalgo.rca(ex)
        assert np.allclose(r, [[1.0, 2.0], [1.0, 0.0]], atol=1e-12)

    # Full bundle_from_exports scale invariance across 500 orders of magnitude
    base_ex = np.array([
        [100.0, 80.0, 60.0, 10.0, 0.0],
        [90.0, 70.0, 5.0, 0.0, 0.0],
        [50.0, 5.0, 5.0, 90.0, 80.0],
        [0.0, 0.0, 10.0, 80.0, 100.0],
        [10.0, 60.0, 70.0, 0.0, 5.0],
    ])
    ref = hidalgo.bundle_from_exports(base_ex, tol=1e-13)
    for factor in (1e250, 1e-250):
        scaled = hidalgo.bundle_from_exports(base_ex * factor, tol=1e-13)
        assert np.allclose(scaled["eci"], ref["eci"], atol=1e-12)
        assert np.allclose(scaled["pci"], ref["pci"], atol=1e-12)


def test_python_api_input_dimension_dtype_and_max_iters_guards():
    valid_m = np.tri(5, 5, dtype=np.float64)

    # 0D, 1D, 3D arrays raise explicit ValueError (not opaque PyO3 TypeError)
    for bad_shape in (5.0, [1.0, 2.0, 3.0], np.ones((3, 3, 3))):
        with pytest.raises(ValueError, match="2D array"):
            hidalgo.rca(bad_shape)
        with pytest.raises(ValueError, match="2D array"):
            hidalgo.bundle_from_exports(bad_shape)
        with pytest.raises(ValueError, match="2D array"):
            hidalgo.bundle_from_rca(bad_shape)
        with pytest.raises(ValueError, match="2D array"):
            hidalgo.bundle_from_m(bad_shape)

    # Complex inputs rejected rather than silently truncating imaginary parts
    for dtype in (np.complex64, np.complex128):
        z = np.array([[1 + 2j, 0], [0, 1]], dtype=dtype)
        with pytest.raises(ValueError, match="real-valued"):
            hidalgo.rca(z)
        with pytest.raises(ValueError, match="real-valued"):
            hidalgo.bundle_from_m(z)

    # Non-numeric arrays rejected cleanly
    with pytest.raises(ValueError, match="numeric"):
        hidalgo.rca([["a", "b"], ["c", "d"]])

    # max_iters validation: reject negative / bool / float; accept numpy integer
    with pytest.raises(ValueError, match="non-negative"):
        hidalgo.bundle_from_m(valid_m, max_iters=-1)
    for bad_iters in (True, False, 1.5, "100"):
        with pytest.raises(TypeError, match="max_iters"):
            hidalgo.bundle_from_m(valid_m, max_iters=bad_iters)
    ok_np_int = hidalgo.bundle_from_m(valid_m, max_iters=np.int64(5000))
    assert ok_np_int["eci_converged"] and ok_np_int["pci_converged"]

    # Empty 2D arrays: rca preserves shape; bundles raise complexity undefined
    for shape in ((0, 0), (0, 5), (5, 0)):
        empty = np.zeros(shape, dtype=np.float64)
        r = hidalgo.rca(empty)
        assert r.shape == shape and r.dtype == np.float64
        with pytest.raises(ValueError, match="complexity undefined"):
            hidalgo.bundle_from_m(empty)
        with pytest.raises(ValueError, match="complexity undefined"):
            hidalgo.bundle_from_exports(empty)


def test_adversarial_memory_layouts_negative_strides_readonly_and_broadcast():
    base = np.array([
        [1.0, 1.0, 1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0, 0.0, 1.0],
    ])
    # Negative-stride reversed view must match contiguous copy bit-for-bit
    rev_view = base[::-1, ::-1]
    out_view = hidalgo.bundle_from_m(rev_view)
    out_copy = hidalgo.bundle_from_m(rev_view.copy())
    for key in ("eci", "pci", "proximity", "density"):
        assert np.array_equal(out_view[key], out_copy[key])

    # Read-only buffer and IEEE-754 negative zeros
    ro = base.copy()
    ro.setflags(write=False)
    out_ro = hidalgo.bundle_from_m(ro)
    out_neg_zero = hidalgo.bundle_from_m(np.where(base == 0.0, -0.0, base))
    out_ref = hidalgo.bundle_from_m(base)
    for key in ("eci", "pci", "proximity", "density"):
        assert np.array_equal(out_ro[key], out_ref[key])
        assert np.array_equal(out_neg_zero[key], out_ref[key])

    # Zero-stride broadcast view
    bcast = np.broadcast_to(np.array([10.0, 20.0, 30.0]), (4, 3))
    r_bcast = hidalgo.rca(bcast)
    assert np.allclose(r_bcast, np.ones((4, 3)), atol=1e-12)


def test_adversarial_graph_topologies_high_multiplicity_and_nearly_rank_one():
    # Complement of identity J_n - I_n: biregular, repeated lambda2 = 1/(n-1)^2,
    # and negative singular value -1/(n-1) on 1^perp
    for n in (3, 5, 8):
        m = np.ones((n, n), dtype=np.float64) - np.eye(n, dtype=np.float64)
        out = hidalgo.bundle_from_m(m, tol=1e-13)
        expected_l2 = 1.0 / ((n - 1) ** 2)
        assert out["eci_converged"] and out["pci_converged"]
        assert np.isclose(out["eci_eigenvalue"], expected_l2, atol=1e-12)
        assert np.isclose(out["pci_eigenvalue"], expected_l2, atol=1e-12)
        kp = m.sum(axis=0)
        assert np.isclose(_corr(out["pci"], (m.T @ out["eci"]) / kp), 1.0, atol=1e-11)

    # Bipartite cycles (biregular k_c = k_p = 2): exact lambda2 = cos^2(pi / n)
    for n in (4, 6, 8):
        m = np.eye(n, dtype=np.float64) + np.roll(np.eye(n, dtype=np.float64), 1, axis=1)
        out = hidalgo.bundle_from_m(m, tol=1e-13)
        expected_l2 = float(np.cos(np.pi / n) ** 2)
        assert out["eci_converged"] and out["pci_converged"]
        assert np.isclose(out["eci_eigenvalue"], expected_l2, atol=1e-12)
        assert np.isclose(_corr(out["pci"], (m.T @ out["eci"]) / m.sum(axis=0)), 1.0, atol=1e-11)

    # Nearly rank-1: J_n - e_{00} has exact lambda2 = 1 / n^2
    for n in (5, 20):
        m = np.ones((n, n), dtype=np.float64)
        m[0, 0] = 0.0
        out = hidalgo.bundle_from_m(m, tol=1e-13)
        ref_eci, ref_pci, ref_l2, _, _ = _numpy_reference(m)
        assert out["eci_converged"] and out["pci_converged"]
        assert np.isclose(out["eci_eigenvalue"], 1.0 / (n * n), atol=1e-12)
        assert np.isclose(out["eci_eigenvalue"], ref_l2, atol=1e-12)
        assert np.allclose(out["eci"], ref_eci, atol=1e-9)
        assert np.allclose(out["pci"], ref_pci, atol=1e-9)

    # Disconnected 3-component unbalanced graph: lambda2 == 1.0, duality preserved
    m3 = np.zeros((7, 8), dtype=np.float64)
    m3[0:2, 0:2] = 1.0
    m3[2:4, 2:5] = [[1, 1, 0], [1, 1, 1]]
    m3[4:7, 5:8] = [[1, 1, 1], [1, 1, 0], [1, 0, 0]]
    out3 = hidalgo.bundle_from_m(m3, tol=1e-13)
    assert out3["eci_converged"] and out3["pci_converged"]
    assert np.isclose(out3["eci_eigenvalue"], 1.0, atol=1e-12)
    assert np.isclose(out3["pci_eigenvalue"], 1.0, atol=1e-12)
    assert np.isclose(_corr(out3["pci"], (m3.T @ out3["eci"]) / m3.sum(axis=0)), 1.0, atol=1e-11)


def test_transpose_duality_and_extreme_aspect_ratios():
    # Transpose symmetry: swapping countries and products maps (ECI, PCI) -> (-PCI, -ECI)
    m = np.tri(7, 11, k=2, dtype=np.float64)
    b1 = hidalgo.bundle_from_m(m, tol=1e-13)
    b2 = hidalgo.bundle_from_m(m.T, tol=1e-13)
    assert np.isclose(b1["eci_eigenvalue"], b2["eci_eigenvalue"], atol=1e-12)
    assert np.allclose(b2["eci"], -b1["pci"], atol=1e-11)
    assert np.allclose(b2["pci"], -b1["eci"], atol=1e-11)

    # Extreme rectangular aspect ratios (3x150 and 150x3) match dense eigh
    rng = np.random.default_rng(20261225)
    wide = (rng.random((3, 150)) < 0.4).astype(np.float64)
    wide[:, :3] = np.eye(3)
    for mat in (wide, wide.T):
        out = hidalgo.bundle_from_m(mat, tol=1e-13)
        ref_eci, ref_pci, ref_l2, ref_phi, ref_dens = _numpy_reference(mat)
        assert out["eci_converged"] and out["pci_converged"]
        assert np.isclose(out["eci_eigenvalue"], ref_l2, atol=1e-12)
        assert np.isclose(out["pci_eigenvalue"], ref_l2, atol=1e-12)
        assert np.allclose(out["eci"], ref_eci, atol=1e-9)
        assert np.allclose(out["pci"], ref_pci, atol=1e-9)
        assert np.allclose(out["proximity"], ref_phi, atol=1e-12)
        assert np.allclose(out["density"], ref_dens, atol=1e-12)


def test_non_convergence_diagnostics_and_residual_definition():
    m = np.tri(8, 10, k=1, dtype=np.float64)

    # Zero iterations reports unconverged with finite positive residual and valid z-scores
    unconv = hidalgo.bundle_from_m(m, max_iters=0, tol=1e-12)
    assert not unconv["eci_converged"]
    assert np.isfinite(unconv["eci_residual"]) and unconv["eci_residual"] > 1e-12
    assert np.all(np.isfinite(unconv["eci"])) and np.all(np.isfinite(unconv["pci"]))

    # Rank-1 all-ones must still raise even at max_iters=0
    with pytest.raises(ValueError, match="complexity undefined"):
        hidalgo.bundle_from_m(np.ones((5, 5), dtype=np.float64), max_iters=0)

    # Independent verification that reported eci_residual equals ||S_c v - mu v||_2
    conv = hidalgo.bundle_from_m(m, max_iters=100_000, tol=1e-13)
    assert conv["eci_converged"] and conv["pci_converged"]
    assert conv["eci_residual"] < 1e-13 and conv["pci_residual"] < 1e-13
    mk = m[conv["kept_countries"]][:, conv["kept_products"]]
    kc = mk.sum(axis=1)
    kp = mk.sum(axis=0)
    x = (mk / np.sqrt(kc)[:, None]) / np.sqrt(kp)[None, :]
    sc = x @ x.T
    # Recover symmetric-coordinate eigenvector v from z-scored eci:
    # raw = eci * a + b with w1^T (sqrt(kc) * raw) = 0 => b = -(kc . eci) / sum(kc)
    raw_up_to_scale = conv["eci"] - np.dot(kc, conv["eci"]) / kc.sum()
    v = raw_up_to_scale * np.sqrt(kc)
    v /= np.linalg.norm(v)
    mu = float(v @ (sc @ v))
    res_check = float(np.linalg.norm(sc @ v - mu * v))
    assert np.isclose(mu, conv["eci_eigenvalue"], atol=1e-13)
    assert np.isclose(res_check, conv["eci_residual"], atol=1e-14)


def test_rca_full_f64_600_order_dynamic_range_and_subnormals():
    # Regression: spans exceeding 300 orders when max_val > 1e150 must not
    # underflow tiny cells before summing (exact binary-exponent normalization).
    for big, small in ((1e151, 1e-180), (1e200, 1e-180), (1e308, 1e-300), (1e308, 1e-320)):
        ex = np.array([[big, small], [big, 0.0]], dtype=np.float64)
        r = hidalgo.rca(ex)
        assert np.allclose(r, [[1.0, 2.0], [1.0, 0.0]], atol=1e-12)

    # Tiny country exporting a mainstream product in a huge world (608 orders)
    ex_tiny_c = np.array([[1e308, 1e308], [1e-300, 0.0]], dtype=np.float64)
    r_tiny_c = hidalgo.rca(ex_tiny_c)
    assert np.allclose(r_tiny_c, [[1.0, 1.0], [2.0, 0.0]], atol=1e-12)


def test_python_api_rejects_temporal_string_and_bool_scalar_parameters():
    valid_m = np.tri(5, 5, dtype=np.float64)

    # Temporal, string (even numeric strings), bytes, and structured dtypes rejected
    dt = np.array(
        [["2026-01-01", "2026-01-02"], ["2026-01-03", "2026-01-04"]],
        dtype="datetime64[D]",
    )
    td = np.array([[1, 2], [3, 4]], dtype="timedelta64[D]")
    str_num = np.array([["10.0", "0.0"], ["0.0", "10.0"]])
    bytes_num = np.array([[b"10.0", b"0.0"], [b"0.0", b"10.0"]])
    structured = np.zeros((2, 2), dtype=[("a", "f8"), ("b", "f8")])
    for bad in (dt, td, str_num, bytes_num, structured):
        with pytest.raises(ValueError, match="numeric"):
            hidalgo.rca(bad)
        with pytest.raises(ValueError, match="numeric"):
            hidalgo.bundle_from_m(bad)

    # bool / np.bool_ / non-real scalar parameters rejected cleanly with TypeError
    for bad_scalar in (True, False, np.bool_(True), "1.0", 1 + 0j, None):
        with pytest.raises(TypeError, match="tol"):
            hidalgo.bundle_from_m(valid_m, tol=bad_scalar)
        with pytest.raises(TypeError, match="threshold"):
            hidalgo.bundle_from_rca(valid_m, threshold=bad_scalar)
        with pytest.raises(TypeError, match="threshold"):
            hidalgo.bundle_from_exports(valid_m, threshold=bad_scalar)
    with pytest.raises(TypeError, match="max_iters"):
        hidalgo.bundle_from_m(valid_m, max_iters=np.bool_(True))

    # Non-native big-endian float64 and float16 remain accepted and exact
    for dtype in (">f8", np.float16):
        ex = np.array([[10.0, 0.0], [0.0, 10.0]], dtype=dtype)
        assert np.allclose(hidalgo.rca(ex), [[2.0, 0.0], [0.0, 2.0]], atol=1e-12)


def test_mirrored_zero_degree_correlation_and_singleton_component_duality():
    # Two identical mirrored blocks weakly bridged: non-constant degrees, yet
    # corr(eci, kc) == 0 and corr(pci, kp) == 0 by symmetry; duality must hold.
    block = np.tri(4, 4, dtype=np.float64)
    m_mir = np.zeros((8, 8), dtype=np.float64)
    m_mir[:4, :4] = block
    m_mir[4:, 4:] = block
    m_mir[3, 4] = 1.0
    m_mir[7, 0] = 1.0
    out_mir = hidalgo.bundle_from_m(m_mir, tol=1e-13)
    _, _, ref_l2, _, _ = _numpy_reference(m_mir)
    assert out_mir["eci_converged"] and out_mir["pci_converged"]
    assert np.isclose(out_mir["eci_eigenvalue"], ref_l2, atol=1e-12)
    assert np.isclose(out_mir["pci_eigenvalue"], ref_l2, atol=1e-12)
    assert abs(_corr(out_mir["eci"], out_mir["diversity"])) < 1e-12
    assert np.isclose(
        _corr(out_mir["pci"], (m_mir.T @ out_mir["eci"]) / m_mir.sum(axis=0)),
        1.0,
        atol=1e-12,
    )

    # Singleton isolated component (1x1) alongside a 5x5 nested block: lambda2 == 1.0
    m_sing = np.zeros((6, 6), dtype=np.float64)
    m_sing[0, 0] = 1.0
    m_sing[1:, 1:] = np.tri(5, 5, dtype=np.float64)
    out_sing = hidalgo.bundle_from_m(m_sing, tol=1e-13)
    assert out_sing["eci_converged"] and out_sing["pci_converged"]
    assert np.isclose(out_sing["eci_eigenvalue"], 1.0, atol=1e-12)
    assert np.isclose(out_sing["pci_eigenvalue"], 1.0, atol=1e-12)
    assert np.isclose(
        _corr(out_sing["pci"], (m_sing.T @ out_sing["eci"]) / m_sing.sum(axis=0)),
        1.0,
        atol=1e-12,
    )


def test_very_small_lambda2_nearly_rank_one_large_n():
    # J_n - e_{00} has exact lambda2 = 1 / n^2 (down to 2.5e-5 at n=200);
    # solver must converge cleanly without triggering the null-space guard.
    for n in (100, 200):
        m = np.ones((n, n), dtype=np.float64)
        m[0, 0] = 0.0
        out = hidalgo.bundle_from_m(m, tol=1e-13)
        expected = 1.0 / (n * n)
        assert out["eci_converged"] and out["pci_converged"]
        assert out["eci_residual"] < 1e-13 and out["pci_residual"] < 1e-13
        assert np.isclose(out["eci_eigenvalue"], expected, atol=1e-12)
        assert np.isclose(out["pci_eigenvalue"], expected, atol=1e-12)
        assert np.isclose(
            _corr(out["pci"], (m.T @ out["eci"]) / m.sum(axis=0)),
            1.0,
            atol=1e-11,
        )
