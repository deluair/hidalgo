//! Second eigenvector of a reflections matrix, found matrix-free by deflated
//! power iteration on the symmetric similar operator.
//!
//! # Operator
//!
//! The reflections operator `Mtilde = D^-1 A D_other^-1 A^T` is similar to
//! `S = D^-1/2 A D_other^-1 A^T D^-1/2`, and `S = X X^T` with
//! `X = D^-1/2 A D_other^-1/2`, so `S` is symmetric positive semi-definite: its
//! spectrum lies in `[0, 1]`, with the trivial top pair `(1, sqrt(d))`. We
//! iterate on `S` and undo the similarity at the end (`raw = v / sqrt(d)`).
//!
//! Because no eigenvalue of `S` is negative, plain power iteration deflated
//! against `sqrt(d)` already converges to the second eigenvector, at rate
//! `lambda3 / lambda2`. There is nothing for a spectral shift to fix, and a
//! shift only hurts: iterating on `S + I` changes the rate to
//! `(1 + lambda3) / (1 + lambda2)`, which is strictly closer to 1.
//!
//! # Initialization, deflation, and null-space detection
//!
//! A high-symmetry starting vector such as `[1, -1, 1, -1, ...]` can lie
//! exactly inside a symmetry-invariant subspace of a paired or block-symmetric
//! trade matrix (making it orthogonal to the true second eigenvector). We
//! therefore initialize deterministically with a SplitMix64 hash mapped to
//! `(-1, 1)`, apply two-pass Gram-Schmidt deflation against `w1` (Kahan-Parlett
//! re-orthogonalization), and test whether `||S_perp v||` collapses to machine
//! zero *before* testing `residual < tol`. On a rank-1 matrix (`lambda2 == 0`,
//! e.g. every country exports every product), a second deterministic seed is
//! checked before concluding the deflated subspace is null and reporting
//! `converged = false, eigenvalue = 0.0` with a zero `raw` vector.
//!
//! # Stopping rule
//!
//! Convergence is declared on the eigenvalue residual `||S v - mu v||` with
//! `mu` the Rayleigh quotient, not on the step between successive iterates.
//! The step is the wrong quantity to test. If the angular error decays
//! geometrically at rate `r`, the step is only `(1 - r)` times the error still
//! outstanding, so a squared-cosine step test `1 - <v_k, v_k-1> < tol` actually
//! halts at an eigenvector error of roughly `tol / (1 - r)^2`.
//!
//! That amplification is not academic. On the 2024 TradeWeave country matrix
//! (226 countries x 4762 HS92 products) the country-side spectrum is
//! `lambda2 = 0.2760`, `lambda3 = 0.2135`: well separated, `lambda3 / lambda2 =
//! 0.7735`. Under the old `S + I` shift the rate was 0.9510, giving an
//! amplification of `1 / (1 - r)^2 ~ 4.2e2`; at the default `tol = 1e-12` the
//! returned ECI was `5.6e-10` off true in `1 - cos`, enough to transpose one
//! adjacent pair of country ranks against NumPy's full eigendecomposition.
//!
//! The residual test has no such amplification. By Davis-Kahan the angle to the
//! true eigenvector is bounded by `||S v - mu v|| / gap`, `gap` being the
//! distance from `mu` to the rest of the spectrum. On that same matrix, with
//! `gap = 6.3e-2` and `tol = 1e-12`, the bound is an angle of `1.6e-11`, i.e. a
//! `1 - cos` below f64 resolution; measured, hidalgo now matches NumPy's ECI
//! ranking exactly. Accuracy is therefore governed by the spectral gap, and a
//! caller facing a genuinely near-degenerate `lambda2 ~ lambda3` should read
//! `SecondEig::eigenvalue` and `SecondEig::residual` rather than assume the
//! ranking is resolved.

/// Raw second eigenvector of the reflections matrix (before standardization).
pub struct SecondEig {
    pub raw: Vec<f64>,
    pub iters: usize,
    pub converged: bool,
    /// Rayleigh quotient at the returned vector: the estimate of `lambda2` of `S`.
    pub eigenvalue: f64,
    /// `||S v - mu v||` at the returned vector, deflated against the trivial top
    /// eigenvector. This is the quantity compared against `tol`.
    pub residual: f64,
}

const SEED_PRIMARY: u64 = 0x517c_c1b7_2722_0a95;
const SEED_FALLBACK: u64 = 0x9e37_79b9_7f4a_7c15;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Scale `v` to unit length; returns the norm it had (0.0 if `v` was zero).
fn normalize(v: &mut [f64]) -> f64 {
    let n = dot(v, v).sqrt();
    if n > 0.0 && n.is_finite() {
        for x in v.iter_mut() {
            *x /= n;
        }
        n
    } else {
        0.0
    }
}

/// Two-pass classical Gram-Schmidt deflation against unit vector `w1`
/// (Kahan-Parlett "twice is enough"), preventing `w1` roundoff leakage.
fn deflate_w1(v: &mut [f64], w1: &[f64]) {
    for _ in 0..2 {
        let c = dot(w1, v);
        for (vi, &wi) in v.iter_mut().zip(w1) {
            *vi -= c * wi;
        }
    }
}

/// Deterministic pseudo-random unit vector orthogonal to `w1`.
fn init_vector(n: usize, seed: u64, w1: &[f64]) -> Vec<f64> {
    const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);
    let mut v: Vec<f64> = (0..n)
        .map(|i| {
            let bits = splitmix64(seed.wrapping_add((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            ((bits >> 11) as f64) * INV_2_53 * 2.0 - 1.0
        })
        .collect();
    deflate_w1(&mut v, w1);
    if normalize(&mut v) == 0.0 && n >= 2 {
        // Extremely unlikely fallback if hash coincided with w1: use basis e_0 - e_1.
        v.fill(0.0);
        v[0] = 1.0;
        v[1] = -1.0;
        deflate_w1(&mut v, w1);
        normalize(&mut v);
    }
    v
}

/// Second eigenvector of Mtilde = D^{-1} A D_other^{-1} A^T, solved matrix-free
/// on the symmetric similar S via deflated power iteration, stopped on the
/// eigenvalue residual `||S v - mu v|| < tol`. See the module docs.
///
/// `d` is the primary-axis degree vector (len `n`), `d_other` the other axis.
/// `apply_a(x_other) -> A x` (len `n`); `apply_at(x_n) -> A^T x` (len other).
pub fn second_eigenvector<FA, FT>(
    n: usize,
    d: &[f64],
    d_other: &[f64],
    apply_a: FA,
    apply_at: FT,
    max_iters: usize,
    tol: f64,
) -> SecondEig
where
    FA: Fn(&[f64]) -> Vec<f64>,
    FT: Fn(&[f64]) -> Vec<f64>,
{
    second_eigenvector_with_init(n, d, d_other, apply_a, apply_at, max_iters, tol, None)
}

/// Same as `second_eigenvector`, with an optional starting guess `init` in the
/// symmetric `S` coordinates (e.g., the SVD dual vector `X^T w_c` when solving
/// the product side after the country side). The guess is deflated against `w1`,
/// normalized, and verified against the exact `||S v - mu v|| < tol` residual.
#[allow(clippy::too_many_arguments)]
pub fn second_eigenvector_with_init<FA, FT>(
    n: usize,
    d: &[f64],
    d_other: &[f64],
    apply_a: FA,
    apply_at: FT,
    max_iters: usize,
    tol: f64,
    init: Option<&[f64]>,
) -> SecondEig
where
    FA: Fn(&[f64]) -> Vec<f64>,
    FT: Fn(&[f64]) -> Vec<f64>,
{
    if n < 2 || d.len() != n || !tol.is_finite() || tol <= 0.0 {
        return SecondEig {
            raw: vec![0.0; n],
            iters: 0,
            converged: false,
            eigenvalue: 0.0,
            residual: f64::NAN,
        };
    }

    let inv_sqrt_d: Vec<f64> =
        d.iter().map(|&v| if v.is_finite() && v > 0.0 { 1.0 / v.sqrt() } else { 0.0 }).collect();
    let inv_d_other: Vec<f64> =
        d_other.iter().map(|&v| if v.is_finite() && v > 0.0 { 1.0 / v } else { 0.0 }).collect();

    // top eigenvector of S: w1 = normalize(sqrt(d))
    let mut w1: Vec<f64> =
        d.iter().map(|&v| if v.is_finite() && v > 0.0 { v.sqrt() } else { 0.0 }).collect();
    if normalize(&mut w1) == 0.0 {
        return SecondEig {
            raw: vec![0.0; n],
            iters: 0,
            converged: false,
            eigenvalue: 0.0,
            residual: f64::NAN,
        };
    }

    let apply_s = |v: &[f64]| -> Vec<f64> {
        let t1: Vec<f64> = v.iter().zip(&inv_sqrt_d).map(|(a, b)| a * b).collect();
        let t2 = apply_at(&t1);
        let t3: Vec<f64> = t2.iter().zip(&inv_d_other).map(|(a, b)| a * b).collect();
        let t4 = apply_a(&t3);
        t4.iter().zip(&inv_sqrt_d).map(|(a, b)| a * b).collect()
    };

    let null_tol = 64.0 * f64::EPSILON * (n as f64).sqrt().max(1.0);

    let mut v = match init {
        Some(u) if u.len() == n && u.iter().all(|x| x.is_finite()) => {
            let mut candidate = u.to_vec();
            // Normalize before deflation so `> null_tol` tests the scale-invariant
            // angle to `w1` rather than depending on the arbitrary norm of `u`.
            if normalize(&mut candidate) > 0.0 {
                deflate_w1(&mut candidate, &w1);
                if normalize(&mut candidate) > null_tol {
                    candidate
                } else {
                    init_vector(n, SEED_PRIMARY, &w1)
                }
            } else {
                init_vector(n, SEED_PRIMARY, &w1)
            }
        }
        _ => init_vector(n, SEED_PRIMARY, &w1),
    };

    let mut sv = apply_s(&v);
    let mut converged = false;
    let mut iters = 0;
    let mut tried_fallback = false;
    let mut mu;
    let mut residual;
    loop {
        // Deflate S v against w1 (two-pass Gram-Schmidt). Exact in theory
        // (S w1 = w1, v _|_ w1), but roundoff leaks w1 back in every step.
        deflate_w1(&mut sv, &w1);

        let sv_norm = dot(&sv, &sv).sqrt();
        if !sv_norm.is_finite() || sv_norm <= null_tol {
            // Deflated image collapsed to machine zero: either the starting
            // vector happened to lie in the null space, or lambda2 == 0
            // (rank-1 matrix, e.g. all-ones). Retry once with an independent
            // deterministic seed before concluding the deflated subspace is null.
            if !tried_fallback && iters == 0 {
                tried_fallback = true;
                v = init_vector(n, SEED_FALLBACK, &w1);
                sv = apply_s(&v);
                continue;
            }
            return SecondEig {
                raw: vec![0.0; n],
                iters,
                converged: false,
                eigenvalue: 0.0,
                residual: sv_norm,
            };
        }

        mu = dot(&v, &sv); // Rayleigh quotient, v is unit-length
        residual = v
            .iter()
            .zip(&sv)
            .map(|(&vi, &svi)| (svi - mu * vi).powi(2))
            .sum::<f64>()
            .sqrt();
        if residual < tol {
            converged = true;
            break;
        }
        if iters >= max_iters {
            break;
        }
        iters += 1;
        v.copy_from_slice(&sv);
        deflate_w1(&mut v, &w1);
        if normalize(&mut v) == 0.0 {
            return SecondEig {
                raw: vec![0.0; n],
                iters,
                converged: false,
                eigenvalue: 0.0,
                residual,
            };
        }
        sv = apply_s(&v);
    }

    let raw: Vec<f64> = v.iter().zip(&inv_sqrt_d).map(|(a, b)| a * b).collect();
    SecondEig { raw, iters, converged, eigenvalue: mu, residual }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Matrix;
    use crate::testutil::jacobi_symmetric;
    use approx::assert_abs_diff_eq;

    fn aligned_cos(a: &[f64], b: &[f64]) -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        (dot / (na * nb)).abs()
    }

    fn degree_vectors(m: &Matrix) -> (Vec<f64>, Vec<f64>) {
        let kc: Vec<f64> = (0..m.rows).map(|i| m.row(i).iter().sum()).collect();
        let mut kp = vec![0.0; m.cols];
        for i in 0..m.rows {
            for (acc, &val) in kp.iter_mut().zip(m.row(i)) {
                *acc += val;
            }
        }
        (kc, kp)
    }

    fn country_oracle(m: &Matrix, kc: &[f64], kp: &[f64]) -> (f64, Vec<f64>) {
        let c = m.rows;
        let inv_sqrt_kc: Vec<f64> = kc.iter().map(|&v| 1.0 / v.sqrt()).collect();
        let inv_kp: Vec<f64> = kp.iter().map(|&v| if v > 0.0 { 1.0 / v } else { 0.0 }).collect();
        let mut s = vec![0.0; c * c];
        for a in 0..c {
            let row_a = m.row(a);
            for b in 0..c {
                let acc: f64 = row_a
                    .iter()
                    .zip(m.row(b))
                    .zip(&inv_kp)
                    .map(|((&ma, &mb), &ik)| ma * mb * ik)
                    .sum();
                s[a * c + b] = inv_sqrt_kc[a] * acc * inv_sqrt_kc[b];
            }
        }
        let (eigvals, eigvecs) = jacobi_symmetric(&s, c);
        let mut idx: Vec<usize> = (0..c).collect();
        idx.sort_by(|&i, &j| eigvals[j].partial_cmp(&eigvals[i]).unwrap());
        let second = idx[1];
        let w2: Vec<f64> = (0..c).map(|k| eigvecs[k * c + second]).collect();
        let raw: Vec<f64> = w2.iter().zip(&inv_sqrt_kc).map(|(a, b)| a * b).collect();
        (eigvals[second], raw)
    }

    fn product_oracle(m: &Matrix, kc: &[f64], kp: &[f64]) -> (f64, Vec<f64>) {
        let p = m.cols;
        let inv_sqrt_kp: Vec<f64> = kp.iter().map(|&v| 1.0 / v.sqrt()).collect();
        let inv_kc: Vec<f64> = kc.iter().map(|&v| if v > 0.0 { 1.0 / v } else { 0.0 }).collect();
        let mut sp = vec![0.0; p * p];
        for a in 0..p {
            for b in 0..p {
                let acc: f64 = inv_kc
                    .iter()
                    .enumerate()
                    .map(|(ci, &ik)| m.get(ci, a) * m.get(ci, b) * ik)
                    .sum();
                sp[a * p + b] = inv_sqrt_kp[a] * acc * inv_sqrt_kp[b];
            }
        }
        let (eigvals, eigvecs) = jacobi_symmetric(&sp, p);
        let mut idx: Vec<usize> = (0..p).collect();
        idx.sort_by(|&i, &j| eigvals[j].partial_cmp(&eigvals[i]).unwrap());
        let second = idx[1];
        let w2: Vec<f64> = (0..p).map(|k| eigvecs[k * p + second]).collect();
        let raw: Vec<f64> = w2.iter().zip(&inv_sqrt_kp).map(|(a, b)| a * b).collect();
        (eigvals[second], raw)
    }

    #[test]
    fn second_eigenvector_matches_jacobi() {
        let m = Matrix::from_row_major(
            4,
            5,
            vec![
                1., 1., 1., 0., 0., // kc=3
                1., 1., 0., 0., 0., // kc=2
                1., 0., 0., 1., 1., // kc=3
                0., 0., 0., 1., 0., // kc=1
            ],
        );
        let (kc, kp) = degree_vectors(&m);
        let got = second_eigenvector(
            m.rows,
            &kc,
            &kp,
            |x| m.matvec(x),
            |x| m.matvec_transpose(x),
            5000,
            1e-13,
        );
        assert!(got.converged, "power iteration did not converge");
        assert!(got.residual < 1e-13, "residual {} not below tol", got.residual);

        let (oracle_lambda2, oracle_raw) = country_oracle(&m, &kc, &kp);
        assert_abs_diff_eq!(got.eigenvalue, oracle_lambda2, epsilon = 1e-13);
        assert_abs_diff_eq!(aligned_cos(&got.raw, &oracle_raw), 1.0, epsilon = 1e-14);
    }

    #[test]
    fn second_eigenvector_random_both_sides() {
        let rows = 8usize;
        let cols = 12usize;
        let mut data = vec![0.0f64; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                if ((i * 7 + j * 3 + 1) % 5) < 3 {
                    data[i * cols + j] = 1.0;
                }
            }
        }
        for i in 0..rows {
            let row_sum: f64 = (0..cols).map(|j| data[i * cols + j]).sum();
            if row_sum == 0.0 {
                data[i * cols + (i % cols)] = 1.0;
            }
        }
        for j in 0..cols {
            let col_sum: f64 = (0..rows).map(|i| data[i * cols + j]).sum();
            if col_sum == 0.0 {
                data[(j % rows) * cols + j] = 1.0;
            }
        }

        let m = Matrix::from_row_major(rows, cols, data);
        let (kc, kp) = degree_vectors(&m);

        let got_c = second_eigenvector(
            rows,
            &kc,
            &kp,
            |x| m.matvec(x),
            |x| m.matvec_transpose(x),
            100_000,
            1e-13,
        );
        assert!(got_c.converged, "country side did not converge");
        assert!(got_c.residual < 1e-13, "country residual {}", got_c.residual);
        let (oracle_lc, oracle_raw_c) = country_oracle(&m, &kc, &kp);
        assert_abs_diff_eq!(got_c.eigenvalue, oracle_lc, epsilon = 1e-13);
        assert_abs_diff_eq!(aligned_cos(&got_c.raw, &oracle_raw_c), 1.0, epsilon = 1e-14);

        let got_p = second_eigenvector(
            cols,
            &kp,
            &kc,
            |x| m.matvec_transpose(x),
            |x| m.matvec(x),
            100_000,
            1e-13,
        );
        assert!(got_p.converged, "product side did not converge");
        assert!(got_p.residual < 1e-13, "product residual {}", got_p.residual);
        let (oracle_lp, oracle_raw_p) = product_oracle(&m, &kc, &kp);
        assert_abs_diff_eq!(got_p.eigenvalue, oracle_lp, epsilon = 1e-13);
        assert_abs_diff_eq!(aligned_cos(&got_p.raw, &oracle_raw_p), 1.0, epsilon = 1e-14);
        // Exact SVD duality: country and product sides share the exact same lambda2
        assert_abs_diff_eq!(got_c.eigenvalue, got_p.eigenvalue, epsilon = 1e-13);
    }

    #[test]
    fn paired_country_and_block_symmetric_graphs_do_not_collapse_to_wrong_eigenspace() {
        // Regression for the old [1, -1, 1, -1] init which was exactly
        // orthogonal to the true lambda2 eigenvector on paired rows.
        let m_paired = Matrix::from_row_major(
            4,
            4,
            vec![
                1., 1., 1., 0.,
                1., 1., 1., 0.,
                1., 0., 0., 1.,
                1., 0., 0., 1.,
            ],
        );
        let (kc1, kp1) = degree_vectors(&m_paired);
        let got1 = second_eigenvector(
            4,
            &kc1,
            &kp1,
            |x| m_paired.matvec(x),
            |x| m_paired.matvec_transpose(x),
            10_000,
            1e-13,
        );
        assert!(got1.converged);
        let (oracle_l1, oracle_raw1) = country_oracle(&m_paired, &kc1, &kp1);
        assert_abs_diff_eq!(got1.eigenvalue, 7.0 / 12.0, epsilon = 1e-13);
        assert_abs_diff_eq!(got1.eigenvalue, oracle_l1, epsilon = 1e-13);
        assert_abs_diff_eq!(aligned_cos(&got1.raw, &oracle_raw1), 1.0, epsilon = 1e-14);

        // 6-country block-symmetric chain where [1, -1, 1, -1, 1, -1] used to
        // converge falsely to lambda4 = 1/9 instead of lambda2 ~ 0.7291.
        let m_chain = Matrix::from_row_major(
            6,
            6,
            vec![
                1., 1., 1., 0., 0., 0.,
                1., 1., 0., 1., 0., 0.,
                0., 0., 1., 1., 1., 0.,
                0., 0., 1., 1., 0., 1.,
                0., 0., 0., 0., 1., 1.,
                0., 0., 0., 0., 1., 1.,
            ],
        );
        let (kc2, kp2) = degree_vectors(&m_chain);
        let got2 = second_eigenvector(
            6,
            &kc2,
            &kp2,
            |x| m_chain.matvec(x),
            |x| m_chain.matvec_transpose(x),
            10_000,
            1e-13,
        );
        assert!(got2.converged);
        let (oracle_l2, oracle_raw2) = country_oracle(&m_chain, &kc2, &kp2);
        assert_abs_diff_eq!(got2.eigenvalue, oracle_l2, epsilon = 1e-13);
        assert_abs_diff_eq!(aligned_cos(&got2.raw, &oracle_raw2), 1.0, epsilon = 1e-14);
    }

    #[test]
    fn rank_one_all_ones_reports_non_convergence_and_zero_eigenvalue() {
        // Complete bipartite graph: every country exports every product,
        // so lambda2 = 0 and no second eigendirection exists.
        let m = Matrix::from_row_major(5, 5, vec![1.0; 25]);
        let (kc, kp) = degree_vectors(&m);
        let got = second_eigenvector(
            5,
            &kc,
            &kp,
            |x| m.matvec(x),
            |x| m.matvec_transpose(x),
            1000,
            1e-12,
        );
        assert!(!got.converged, "rank-1 matrix must not claim convergence");
        assert_eq!(got.eigenvalue, 0.0);
        assert!(got.raw.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn disconnected_bipartite_graph_converges_to_unit_second_eigenvalue() {
        // Two disconnected components -> lambda1 = lambda2 = 1.0.
        let m = Matrix::from_row_major(
            4,
            4,
            vec![
                1., 1., 0., 0.,
                1., 1., 0., 0.,
                0., 0., 1., 1.,
                0., 0., 1., 1.,
            ],
        );
        let (kc, kp) = degree_vectors(&m);
        let got = second_eigenvector(
            4,
            &kc,
            &kp,
            |x| m.matvec(x),
            |x| m.matvec_transpose(x),
            1000,
            1e-13,
        );
        assert!(got.converged);
        assert_abs_diff_eq!(got.eigenvalue, 1.0, epsilon = 1e-13);
        // Component 0 countries equal; component 1 countries equal and opposite sign
        assert_abs_diff_eq!(got.raw[0], got.raw[1], epsilon = 1e-13);
        assert_abs_diff_eq!(got.raw[2], got.raw[3], epsilon = 1e-13);
        assert!(got.raw[0] * got.raw[2] < 0.0);
    }

    #[test]
    fn invalid_size_or_tol_returns_non_converged() {
        let m = Matrix::from_row_major(1, 2, vec![1.0, 1.0]);
        let g1 = second_eigenvector(1, &[2.0], &[1.0, 1.0], |x| m.matvec(x), |x| m.matvec_transpose(x), 100, 1e-12);
        assert!(!g1.converged);

        let m2 = Matrix::from_row_major(3, 3, vec![1., 0., 0., 1., 1., 0., 1., 1., 1.]);
        let (kc, kp) = degree_vectors(&m2);
        for bad_tol in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
            let g = second_eigenvector(
                3,
                &kc,
                &kp,
                |x| m2.matvec(x),
                |x| m2.matvec_transpose(x),
                100,
                bad_tol,
            );
            assert!(!g.converged);
        }
    }

    #[test]
    fn warm_start_scale_invariance_and_collinear_w1_rejection() {
        let m = Matrix::from_row_major(
            4,
            5,
            vec![
                1., 1., 1., 0., 0.,
                1., 1., 0., 0., 0.,
                1., 0., 0., 1., 1.,
                0., 0., 0., 1., 0.,
            ],
        );
        let (kc, kp) = degree_vectors(&m);
        let (oracle_l2, oracle_raw) = country_oracle(&m, &kc, &kp);
        // Symmetric-coordinate eigenvector w2 = sqrt(kc) * raw
        let mut w2: Vec<f64> = oracle_raw.iter().zip(&kc).map(|(&r, &d)| r * d.sqrt()).collect();
        normalize(&mut w2);
        let mut w1: Vec<f64> = kc.iter().map(|&d| d.sqrt()).collect();
        normalize(&mut w1);

        // Tiny-norm exact warm-start (1e-15 * w2) must be accepted and converge at 0 iters
        let tiny_init: Vec<f64> = w2.iter().map(|&x| x * 1e-15).collect();
        let got_tiny = second_eigenvector_with_init(
            4,
            &kc,
            &kp,
            |x| m.matvec(x),
            |x| m.matvec_transpose(x),
            1000,
            1e-12,
            Some(&tiny_init),
        );
        assert!(got_tiny.converged);
        assert_eq!(got_tiny.iters, 0, "tiny-norm exact warm-start should converge immediately");
        assert_abs_diff_eq!(got_tiny.eigenvalue, oracle_l2, epsilon = 1e-12);

        // Huge-norm nearly-collinear w1 guess (1e10 * w1 + 1e-4 * w2 -> angle ~ 1e-14)
        // plus degenerate zero / NaN guesses must cleanly fall back and still converge.
        let near_w1: Vec<f64> = w1.iter().zip(&w2).map(|(&a, &b)| 1e10 * a + 1e-4 * b).collect();
        for bad_init in [near_w1, vec![0.0; 4], vec![f64::NAN, 1.0, -1.0, 0.0]] {
            let got = second_eigenvector_with_init(
                4,
                &kc,
                &kp,
                |x| m.matvec(x),
                |x| m.matvec_transpose(x),
                5000,
                1e-13,
                Some(&bad_init),
            );
            assert!(got.converged);
            assert_abs_diff_eq!(got.eigenvalue, oracle_l2, epsilon = 1e-13);
            assert_abs_diff_eq!(aligned_cos(&got.raw, &oracle_raw), 1.0, epsilon = 1e-14);
        }
    }
}
