//! ECI and PCI from the specialization matrix M.

use crate::eig::{second_eigenvector, second_eigenvector_with_init};
use crate::matrix::Matrix;

pub struct ComplexityResult {
    pub eci: Vec<f64>,            // len = kept countries
    pub pci: Vec<f64>,            // len = kept products (k_p > 0)
    pub diversity: Vec<f64>,      // k_c for kept countries
    pub ubiquity: Vec<f64>,       // k_p for ALL products (len = m.cols)
    pub kept_countries: Vec<usize>,
    pub kept_products: Vec<usize>,
    pub eci_converged: bool,
    pub pci_converged: bool,
    /// `||S v - mu v||` at the returned country-side eigenvector (see `eig`).
    pub eci_residual: f64,
    /// `||S v - mu v||` at the returned product-side eigenvector (see `eig`).
    pub pci_residual: f64,
    /// Rayleigh-quotient estimate of `lambda2` on the country-side operator `S_c`.
    pub eci_eigenvalue: f64,
    /// Rayleigh-quotient estimate of `lambda2` on the product-side operator `S_p`.
    pub pci_eigenvalue: f64,
}

fn safe_mean(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    if m.is_finite() {
        m
    } else {
        v.iter().map(|&x| x / n).sum()
    }
}

/// Population standardization (ddof=0), matching NumPy `.std()`.
///
/// Explicitly rejects constant vectors before computing deviations (avoiding
/// IEEE-754 `mean != v[0]` roundoff producing fake unit z-scores on `[0.1; 3]`),
/// and rescales deviations if raw squared variance or extreme opposite-sign
/// differences overflow or underflow.
fn zscore(v: &[f64]) -> Option<Vec<f64>> {
    if v.is_empty() || !v.iter().all(|x| x.is_finite()) {
        return None;
    }
    if v.iter().all(|&x| x == v[0]) {
        return None;
    }
    let n = v.len() as f64;
    let mean = safe_mean(v);
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    let sd = var.sqrt();
    if sd.is_finite() && sd > 0.0 {
        return Some(v.iter().map(|x| (x - mean) / sd).collect());
    }
    // Overflow/underflow fallback on non-constant finite vectors (e.g. ~1e-200,
    // ~1e200, or opposite-sign values near +/-f64::MAX whose x - mean overflows).
    let max_dev = v.iter().map(|&x| (x - mean).abs()).fold(0.0f64, f64::max);
    let (scale, half_mean) = if max_dev.is_finite() && max_dev > 0.0 {
        (1.0, mean)
    } else {
        (0.5, 0.5 * mean)
    };
    let devs: Vec<f64> = v.iter().map(|&x| x * scale - half_mean).collect();
    let max_s = devs.iter().map(|&d| d.abs()).fold(0.0f64, f64::max);
    if !max_s.is_finite() || max_s == 0.0 {
        return None;
    }
    let sd_scaled = (devs.iter().map(|&d| (d / max_s).powi(2)).sum::<f64>() / n).sqrt();
    if !sd_scaled.is_finite() || sd_scaled == 0.0 {
        return None;
    }
    Some(devs.into_iter().map(|d| (d / max_s) / sd_scaled).collect())
}

fn corr(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    if !a.iter().all(|x| x.is_finite()) || !b.iter().all(|x| x.is_finite()) {
        return 0.0;
    }
    if a.iter().all(|&x| x == a[0]) || b.iter().all(|&x| x == b[0]) {
        return 0.0;
    }
    let ma = safe_mean(a);
    let mb = safe_mean(b);
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (&ai, &bi) in a.iter().zip(b) {
        let (da, db) = (ai - ma, bi - mb);
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    if va.is_finite() && vb.is_finite() && va > 0.0 && vb > 0.0 {
        return cov / (va.sqrt() * vb.sqrt());
    }
    // Overflow/underflow fallback for extreme-magnitude or opposite-sign vectors
    let scaled_devs = |xs: &[f64], m: f64| -> Option<(Vec<f64>, f64)> {
        let raw_max = xs.iter().map(|&x| (x - m).abs()).fold(0.0f64, f64::max);
        let (k, km) = if raw_max.is_finite() && raw_max > 0.0 {
            (1.0, m)
        } else {
            (0.5, 0.5 * m)
        };
        let d: Vec<f64> = xs.iter().map(|&x| x * k - km).collect();
        let s = d.iter().map(|&v| v.abs()).fold(0.0f64, f64::max);
        if !s.is_finite() || s == 0.0 {
            None
        } else {
            Some((d, s))
        }
    };
    let Some((da_vec, sa)) = scaled_devs(a, ma) else { return 0.0 };
    let Some((db_vec, sb)) = scaled_devs(b, mb) else { return 0.0 };
    let (mut cov_s, mut va_s, mut vb_s) = (0.0, 0.0, 0.0);
    for (&da, &db) in da_vec.iter().zip(&db_vec) {
        let (na, nb) = (da / sa, db / sb);
        cov_s += na * nb;
        va_s += na * na;
        vb_s += nb * nb;
    }
    if !va_s.is_finite() || !vb_s.is_finite() || va_s == 0.0 || vb_s == 0.0 {
        0.0
    } else {
        cov_s / (va_s.sqrt() * vb_s.sqrt())
    }
}

/// Correlations with `|r|` at or below this are treated as an exact tie
/// (roundoff on a degree vector or projection that is constant or orthogonal).
const SIGN_TIE_TOL: f64 = 1e-12;

fn negate(v: &mut [f64]) {
    for x in v.iter_mut() {
        *x = -*x;
    }
}

/// Fix the joint sign of (ECI, PCI).
///
/// The eigenvector sign is arbitrary, but ECI and PCI are not independent:
/// they are dual singular vectors of `X = D_c^-1/2 M D_p^-1/2`, so the exact
/// identity `PCI_raw ∝ D_p^-1 M^T ECI_raw` holds (and, after z-scoring,
/// `corr(PCI, D_p^-1 M^T ECI) = +1`): a product's complexity is the mean ECI of
/// its exporters, and a country's ECI is proportional to the mean PCI of its
/// exports. Orienting each side separately by its own degree correlation can
/// violate that identity, so exactly one anchor is chosen and the other side
/// follows by duality:
///
/// 1. Atlas anchor: ECI correlates positively with diversity; PCI then takes
///    the sign of `corr(PCI, mean exporter ECI)`.
/// 2. If diversity is constant (corr is 0): PCI correlates negatively with
///    ubiquity; ECI then takes the sign of `corr(ECI, mean product PCI)`.
/// 3. If both degree vectors are constant (a biregular graph), degrees carry
///    no orientation; the solver's deterministic ECI sign is kept and PCI is
///    aligned to it by duality.
fn orient_signs(eci: &mut [f64], pci: &mut [f64], mkp: &Matrix, kc: &[f64], kp: &[f64]) {
    let avg_exporter_eci = |eci: &[f64]| -> Vec<f64> {
        mkp.matvec_transpose(eci).iter().zip(kp).map(|(&s, &d)| s / d).collect()
    };
    let avg_product_pci = |pci: &[f64]| -> Vec<f64> {
        mkp.matvec(pci).iter().zip(kc).map(|(&s, &d)| s / d).collect()
    };

    let eci_div = corr(eci, kc);
    let pci_ubiq = corr(pci, kp);
    if eci_div.abs() > SIGN_TIE_TOL {
        if eci_div < 0.0 {
            negate(eci);
        }
        let dual = corr(pci, &avg_exporter_eci(eci));
        if dual < -SIGN_TIE_TOL || (dual.abs() <= SIGN_TIE_TOL && pci_ubiq > 0.0) {
            negate(pci);
        }
    } else if pci_ubiq.abs() > SIGN_TIE_TOL {
        if pci_ubiq > 0.0 {
            negate(pci);
        }
        if corr(eci, &avg_product_pci(pci)) < -SIGN_TIE_TOL {
            negate(eci);
        }
    } else if corr(pci, &avg_exporter_eci(eci)) < -SIGN_TIE_TOL {
        negate(pci);
    }
}

/// Compute ECI and PCI from a finite, non-negative specialization matrix M.
///
/// Returns `None` if `m` contains negative or non-finite values, if fewer than
/// 3 countries or 3 products have positive degree, if the deflated reflections
/// operator is null (rank-1 matrix with `lambda2 == 0`), or if standardization
/// has zero variance.
pub fn eci_pci(m: &Matrix, max_iters: usize, tol: f64) -> Option<ComplexityResult> {
    if !tol.is_finite() || tol <= 0.0 {
        return None;
    }
    if !m.data.iter().all(|&v| v.is_finite() && v >= 0.0) {
        return None;
    }

    let (c, p) = (m.rows, m.cols);
    let kc: Vec<f64> = (0..c).map(|i| m.row(i).iter().sum()).collect();
    let mut kp = vec![0.0; p];
    for i in 0..c {
        for (acc, &val) in kp.iter_mut().zip(m.row(i)) {
            *acc += val;
        }
    }
    if !kc.iter().all(|v| v.is_finite()) || !kp.iter().all(|v| v.is_finite()) {
        return None;
    }

    let kept_countries: Vec<usize> = (0..c).filter(|&i| kc[i] > 0.0).collect();
    if kept_countries.len() < 3 {
        return None;
    }
    let kept_products: Vec<usize> = (0..p).filter(|&j| kp[j] > 0.0).collect();
    if kept_products.len() < 3 {
        return None;
    }

    let ck = kept_countries.len();
    let pk = kept_products.len();
    let kc_k: Vec<f64> = kept_countries.iter().map(|&i| kc[i]).collect();
    let kp_pos: Vec<f64> = kept_products.iter().map(|&j| kp[j]).collect();

    // Since M >= 0, dropped zero-degree rows/cols are identically zero and do
    // not alter the positive degrees or reflections operators. Build the
    // reduced (ck x pk) matrix once for both country and product solves.
    let mut mkp = Matrix::zeros(ck, pk);
    for (ni, &oi) in kept_countries.iter().enumerate() {
        let src = m.row(oi);
        for (nj, &oj) in kept_products.iter().enumerate() {
            mkp.set(ni, nj, src[oj]);
        }
    }

    // ---- ECI (country side): Mtilde_c = Dc^-1 Mkp Dp^-1 Mkp^T ----
    let eci_eig = second_eigenvector(
        ck,
        &kc_k,
        &kp_pos,
        |x| mkp.matvec(x),
        |x| mkp.matvec_transpose(x),
        max_iters,
        tol,
    );
    let mut eci = zscore(&eci_eig.raw)?;

    // ---- PCI (product side): Mtilde_p = Dp^-1 Mkp^T Dc^-1 Mkp ----
    // Warm-start from the exact SVD dual vector w_p = D_p^-1/2 Mkp^T eci_raw
    // (since S_c = X X^T and S_p = X^T X share the exact same non-zero spectrum
    // and singular vectors), then independently verify ||S_p v - mu v|| < tol.
    let pci_init: Option<Vec<f64>> = if eci_eig.eigenvalue > 0.0 {
        let mt_raw = mkp.matvec_transpose(&eci_eig.raw);
        let w_p: Vec<f64> = mt_raw
            .iter()
            .zip(&kp_pos)
            .map(|(&v, &d)| v / d.sqrt())
            .collect();
        Some(w_p)
    } else {
        None
    };
    let pci_eig = second_eigenvector_with_init(
        pk,
        &kp_pos,
        &kc_k,
        |x| mkp.matvec_transpose(x),
        |x| mkp.matvec(x),
        max_iters,
        tol,
        pci_init.as_deref(),
    );
    let mut pci = zscore(&pci_eig.raw)?;

    orient_signs(&mut eci, &mut pci, &mkp, &kc_k, &kp_pos);

    Some(ComplexityResult {
        eci,
        pci,
        diversity: kc_k,
        ubiquity: kp,
        kept_countries,
        kept_products,
        eci_converged: eci_eig.converged,
        pci_converged: pci_eig.converged,
        eci_residual: eci_eig.residual,
        pci_residual: pci_eig.residual,
        eci_eigenvalue: eci_eig.eigenvalue,
        pci_eigenvalue: pci_eig.eigenvalue,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn spearman_sign(a: &[f64], b: &[f64]) -> f64 {
        let pa = rank(a);
        let pb = rank(b);
        let n = a.len() as f64;
        let mut d2 = 0.0;
        for i in 0..a.len() {
            d2 += (pa[i] - pb[i]).powi(2);
        }
        1.0 - 6.0 * d2 / (n * (n * n - 1.0))
    }

    fn rank(x: &[f64]) -> Vec<f64> {
        let mut idx: Vec<usize> = (0..x.len()).collect();
        idx.sort_by(|&i, &j| x[i].partial_cmp(&x[j]).unwrap());
        let mut r = vec![0.0; x.len()];
        for (rank, &i) in idx.iter().enumerate() {
            r[i] = rank as f64;
        }
        r
    }

    #[test]
    fn eci_and_pci_order_and_standardize_on_nested_matrix() {
        // Perfectly nested: country i exports the first (i+1) products.
        let c = 6;
        let p = 6;
        let mut data = vec![0.0; c * p];
        for i in 0..c {
            for j in 0..=i {
                data[i * p + j] = 1.0;
            }
        }
        let m = Matrix::from_row_major(c, p, data);
        let res = eci_pci(&m, 20000, 1e-13).expect("defined");
        assert!(res.eci_converged && res.pci_converged);
        assert!(spearman_sign(&res.eci, &res.diversity) > 0.99, "eci should track diversity");
        assert!(spearman_sign(&res.pci, &res.ubiquity) < -0.99, "pci should oppose ubiquity");

        // Exact z-score properties (mean=0, ddof=0 std=1) on both sides
        for vec in [&res.eci, &res.pci] {
            let mean: f64 = vec.iter().sum::<f64>() / vec.len() as f64;
            let sd = (vec.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / vec.len() as f64).sqrt();
            assert_abs_diff_eq!(mean, 0.0, epsilon = 1e-12);
            assert_abs_diff_eq!(sd, 1.0, epsilon = 1e-12);
        }

        // SVD spectral duality: lambda2(S_c) == lambda2(S_p)
        assert_abs_diff_eq!(res.eci_eigenvalue, res.pci_eigenvalue, epsilon = 1e-13);
        // Exact duality relation: PCI is positively collinear with D_p^-1 M^T ECI
        let avg_exp_eci: Vec<f64> = m
            .matvec_transpose(&res.eci)
            .iter()
            .zip(&res.ubiquity)
            .map(|(&s, &k)| s / k)
            .collect();
        assert_abs_diff_eq!(corr(&res.pci, &avg_exp_eci), 1.0, epsilon = 1e-12);
    }

    #[test]
    fn analytical_two_block_paired_matrix_exact_values() {
        // Countries 0,1 export {0,1,2} (k_c=3); countries 2,3 export {0,3} (k_c=2).
        // Exact second eigenvector of Mtilde_c is proportional to [+1, +1, -1, -1]
        // (wait: weighted by D_c so sum_c k_c raw_c = 0 => 3*a + 3*a + 2*b + 2*b = 0 => b = -3/2 a).
        // After z-scoring (ddof=0), [+1, +1, -1, -1] identically!
        let m = Matrix::from_row_major(
            4,
            4,
            vec![
                1., 1., 1., 0.,
                1., 1., 1., 0.,
                1., 0., 0., 1.,
                1., 0., 0., 1.,
            ],
        );
        let res = eci_pci(&m, 10_000, 1e-13).expect("defined");
        assert!(res.eci_converged && res.pci_converged);
        assert_abs_diff_eq!(res.eci_eigenvalue, 7.0 / 12.0, epsilon = 1e-13);
        assert_abs_diff_eq!(res.pci_eigenvalue, 7.0 / 12.0, epsilon = 1e-13);
        assert_abs_diff_eq!(res.eci[0], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(res.eci[1], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(res.eci[2], -1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(res.eci[3], -1.0, epsilon = 1e-12);
    }

    #[test]
    fn zero_rows_and_cols_embedded_leave_results_identical() {
        let base = Matrix::from_row_major(
            4,
            4,
            vec![
                1., 1., 1., 0.,
                1., 1., 0., 0.,
                1., 0., 0., 1.,
                0., 0., 1., 1.,
            ],
        );
        // Embed zero country at row 1 and zero product at col 2
        let padded = Matrix::from_row_major(
            5,
            5,
            vec![
                1., 1., 0., 1., 0.,
                0., 0., 0., 0., 0.,
                1., 1., 0., 0., 0.,
                1., 0., 0., 0., 1.,
                0., 0., 0., 1., 1.,
            ],
        );
        let r_base = eci_pci(&base, 20_000, 1e-13).expect("base defined");
        let r_pad = eci_pci(&padded, 20_000, 1e-13).expect("padded defined");
        assert_eq!(r_pad.kept_countries, vec![0, 2, 3, 4]);
        assert_eq!(r_pad.kept_products, vec![0, 1, 3, 4]);
        assert_eq!(r_pad.ubiquity, vec![3.0, 2.0, 0.0, 2.0, 2.0]);
        for (a, b) in r_base.eci.iter().zip(&r_pad.eci) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-11);
        }
        for (a, b) in r_base.pci.iter().zip(&r_pad.pci) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-11);
        }
    }

    #[test]
    fn uniform_ubiquity_tie_breaker_keeps_pci_consistent_with_eci() {
        // Countries 0,1 have diversity 4; countries 2,3 have diversity 2.
        // All 6 products have identical ubiquity 2 -> corr(pci, kp) == 0.
        // True lambda2 = 0.625 separates {0,1} from {2,3}; products {0,1,2} are
        // exported exclusively by high-ECI countries {0,1}, while product 5 is
        // exported exclusively by low-ECI countries {2,3}.
        let m = Matrix::from_row_major(
            4,
            6,
            vec![
                1., 1., 1., 1., 0., 0.,
                1., 1., 1., 0., 1., 0.,
                0., 0., 0., 1., 0., 1.,
                0., 0., 0., 0., 1., 1.,
            ],
        );
        let res = eci_pci(&m, 20_000, 1e-13).expect("defined");
        assert!(res.eci_converged && res.pci_converged);
        assert_abs_diff_eq!(res.eci_eigenvalue, 0.625, epsilon = 1e-13);
        assert!(res.eci[0] > 0.0 && res.eci[1] > 0.0);
        assert!(res.eci[2] < 0.0 && res.eci[3] < 0.0);
        assert!(res.pci[0] > 0.0 && res.pci[1] > 0.0 && res.pci[2] > 0.0);
        assert!(res.pci[5] < 0.0);
    }

    #[test]
    fn uniform_diversity_tie_breaker_keeps_eci_consistent_with_pci() {
        // Transpose of the uniform-ubiquity matrix: all 6 countries have
        // identical diversity 2 (corr(eci, kc) == 0), while products 0,1 have
        // ubiquity 4 and products 2,3 have ubiquity 2.
        // PCI is oriented negatively with ubiquity (products 2,3 > 0; 0,1 < 0),
        // and the ECI tie-breaker must orient country 5 (exporting rare products
        // 2,3) above countries 0,1,2 (exporting ubiquitous products 0,1).
        let m = Matrix::from_row_major(
            6,
            4,
            vec![
                1., 1., 0., 0.,
                1., 1., 0., 0.,
                1., 1., 0., 0.,
                1., 0., 1., 0.,
                0., 1., 0., 1.,
                0., 0., 1., 1.,
            ],
        );
        let res = eci_pci(&m, 20_000, 1e-13).expect("defined");
        assert!(res.eci_converged && res.pci_converged);
        assert_abs_diff_eq!(res.eci_eigenvalue, 0.625, epsilon = 1e-13);
        assert!(res.pci[2] > 0.0 && res.pci[3] > 0.0);
        assert!(res.pci[0] < 0.0 && res.pci[1] < 0.0);
        assert!(res.eci[5] > 0.0);
        assert!(res.eci[0] < 0.0 && res.eci[1] < 0.0 && res.eci[2] < 0.0);
    }

    fn avg_exporter_eci(m: &Matrix, res: &ComplexityResult) -> Vec<f64> {
        let mut mk = Matrix::zeros(res.kept_countries.len(), res.kept_products.len());
        for (ni, &oi) in res.kept_countries.iter().enumerate() {
            for (nj, &oj) in res.kept_products.iter().enumerate() {
                mk.set(ni, nj, m.get(oi, oj));
            }
        }
        let kp: Vec<f64> = res.kept_products.iter().map(|&j| res.ubiquity[j]).collect();
        mk.matvec_transpose(&res.eci).iter().zip(&kp).map(|(&s, &k)| s / k).collect()
    }

    #[test]
    fn pci_sign_follows_eci_by_duality_when_degree_rules_disagree() {
        // Regression: ECI and PCI used to be oriented independently (ECI by
        // diversity, PCI by -ubiquity). On this weakly nested matrix the two
        // rules disagree, and the old code returned PCI exactly anti-collinear
        // with the mean ECI of each product's exporters (corr = -1), breaking
        // the ECI/PCI duality. ECI keeps the Atlas anchor; PCI follows it.
        let m = Matrix::from_row_major(
            8,
            5,
            vec![
                0., 0., 1., 0., 1.,
                0., 0., 1., 1., 0.,
                1., 0., 0., 0., 0.,
                1., 1., 1., 1., 1.,
                0., 0., 1., 1., 0.,
                1., 0., 0., 0., 0.,
                0., 0., 1., 0., 1.,
                0., 1., 1., 0., 0.,
            ],
        );
        let res = eci_pci(&m, 20_000, 1e-13).expect("defined");
        assert!(res.eci_converged && res.pci_converged);
        assert!(corr(&res.eci, &res.diversity) > 0.0, "Atlas anchor: ECI tracks diversity");
        assert_abs_diff_eq!(corr(&res.pci, &avg_exporter_eci(&m, &res)), 1.0, epsilon = 1e-12);
        // The independent ubiquity rule would have flipped PCI here.
        let kp: Vec<f64> = res.kept_products.iter().map(|&j| res.ubiquity[j]).collect();
        assert!(corr(&res.pci, &kp) > 0.0);
    }

    #[test]
    fn eci_pci_duality_and_diversity_sign_hold_on_pseudo_random_matrices() {
        // Property: for every defined, converged input, corr(ECI, diversity) >= 0
        // and corr(PCI, D_p^-1 M^T ECI) == +1 (exact singular-vector duality).
        let mut state: u64 = 0x2026_1225;
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut checked = 0;
        for _ in 0..400 {
            let c = 4 + (next() * 6.0) as usize;
            let p = 4 + (next() * 6.0) as usize;
            let fill = 0.2 + 0.5 * next();
            let data: Vec<f64> = (0..c * p).map(|_| if next() < fill { 1.0 } else { 0.0 }).collect();
            let m = Matrix::from_row_major(c, p, data);
            let Some(res) = eci_pci(&m, 5_000, 1e-11) else { continue };
            if !(res.eci_converged && res.pci_converged) {
                continue;
            }
            // Skip near-degenerate lambda2 where the dual direction is not unique.
            let dual = avg_exporter_eci(&m, &res);
            let r = corr(&res.pci, &dual);
            if r.abs() < 1.0 - 1e-6 {
                continue;
            }
            assert!(r > 0.0, "PCI anti-collinear with its ECI dual: {m:?}");
            assert!(corr(&res.eci, &res.diversity) >= -SIGN_TIE_TOL, "ECI opposes diversity: {m:?}");
            checked += 1;
        }
        assert!(checked > 200, "too few checked cases: {checked}");
    }

    #[test]
    fn permutation_invariance_of_eci_and_pci() {
        let m = Matrix::from_row_major(
            5,
            5,
            vec![
                1., 1., 1., 1., 0.,
                1., 1., 1., 0., 0.,
                1., 1., 0., 0., 1.,
                1., 0., 0., 1., 1.,
                0., 0., 1., 0., 1.,
            ],
        );
        let row_perm = [3, 0, 4, 1, 2];
        let col_perm = [2, 4, 0, 3, 1];
        let mut perm_data = vec![0.0; 25];
        for (ni, &oi) in row_perm.iter().enumerate() {
            for (nj, &oj) in col_perm.iter().enumerate() {
                perm_data[ni * 5 + nj] = m.get(oi, oj);
            }
        }
        let mp = Matrix::from_row_major(5, 5, perm_data);
        let r1 = eci_pci(&m, 20_000, 1e-14).expect("r1");
        let r2 = eci_pci(&mp, 20_000, 1e-14).expect("r2");
        for (ni, &oi) in row_perm.iter().enumerate() {
            assert_abs_diff_eq!(r2.eci[ni], r1.eci[oi], epsilon = 1e-11);
        }
        for (nj, &oj) in col_perm.iter().enumerate() {
            assert_abs_diff_eq!(r2.pci[nj], r1.pci[oj], epsilon = 1e-11);
        }
    }

    #[test]
    fn undefined_cases_return_none() {
        // Fewer than 3 diversified countries
        let m1 = Matrix::from_row_major(3, 3, vec![1., 1., 1., 0., 0., 0., 0., 0., 0.]);
        assert!(eci_pci(&m1, 1000, 1e-12).is_none());

        // Fewer than 3 exported products
        let m2 = Matrix::from_row_major(4, 3, vec![1., 1., 0., 1., 0., 0., 0., 1., 0., 1., 1., 0.]);
        assert!(eci_pci(&m2, 1000, 1e-12).is_none());

        // Rank-1 all-ones matrix (lambda2 == 0)
        let m3 = Matrix::from_row_major(4, 4, vec![1.0; 16]);
        assert!(eci_pci(&m3, 1000, 1e-12).is_none());

        // Negative or NaN entries rejected
        let mut neg = vec![1.0; 16];
        neg[0] = -1.0;
        assert!(eci_pci(&Matrix::from_row_major(4, 4, neg), 1000, 1e-12).is_none());
        let mut nan = vec![1.0; 16];
        nan[3] = f64::NAN;
        assert!(eci_pci(&Matrix::from_row_major(4, 4, nan), 1000, 1e-12).is_none());
    }

    #[test]
    fn zscore_and_corr_reject_constant_vectors_and_handle_extreme_scales() {
        // Regression: naive mean = sum/n != v[0] for [0.1; 3], [0.1; 7], [1/7; 7]
        // previously produced fake +-1.0 z-scores and nonzero roundoff correlation.
        for constant in [vec![0.1; 3], vec![0.1; 7], vec![1.0 / 7.0; 7], vec![0.3; 5]] {
            assert!(zscore(&constant).is_none(), "constant vector must not z-score: {constant:?}");
            let probe: Vec<f64> = (0..constant.len()).map(|i| (i as f64) * 0.37 + 0.1).collect();
            assert_eq!(corr(&probe, &constant), 0.0);
            assert_eq!(corr(&constant, &probe), 0.0);
        }

        // Extreme-magnitude non-constant vectors whose raw variance underflows/overflows
        let expected_sd = (2.0f64 / 3.0).sqrt();
        for scale in [1e-200, 1e200] {
            let v = vec![1.0 * scale, 2.0 * scale, 3.0 * scale];
            let z = zscore(&v).expect("non-constant extreme scale should z-score");
            assert_abs_diff_eq!(z[0], -1.0 / expected_sd, epsilon = 1e-12);
            assert_abs_diff_eq!(z[1], 0.0, epsilon = 1e-12);
            assert_abs_diff_eq!(z[2], 1.0 / expected_sd, epsilon = 1e-12);
            assert_abs_diff_eq!(corr(&v, &[1.0, 2.0, 3.0]), 1.0, epsilon = 1e-12);
        }

        // Constant non-integer row sums (kc = [0.1; 6]): must fall back to -ubiquity anchor
        let m = Matrix::from_row_major(
            6,
            4,
            vec![
                0.05, 0.05, 0.0, 0.0,
                0.05, 0.05, 0.0, 0.0,
                0.05, 0.05, 0.0, 0.0,
                0.05, 0.0, 0.05, 0.0,
                0.0, 0.05, 0.0, 0.05,
                0.0, 0.0, 0.05, 0.05,
            ],
        );
        let res = eci_pci(&m, 20_000, 1e-13).expect("defined");
        assert!(res.eci_converged && res.pci_converged);
        assert!(res.pci[2] > 0.0 && res.pci[3] > 0.0);
        assert!(res.pci[0] < 0.0 && res.pci[1] < 0.0);
        assert!(res.eci[5] > 0.0);
    }

    #[test]
    fn transpose_duality_biregular_multiplicity_and_nearly_rank_one() {
        // Transpose symmetry on a nested 6x9 rectangular matrix
        let (c, p) = (6, 9);
        let mut data = vec![0.0; c * p];
        for i in 0..c {
            for j in 0..=(i + 2).min(p - 1) {
                data[i * p + j] = 1.0;
            }
        }
        let m = Matrix::from_row_major(c, p, data);
        let mut mt_data = vec![0.0; p * c];
        for i in 0..c {
            for j in 0..p {
                mt_data[j * c + i] = m.get(i, j);
            }
        }
        let mt = Matrix::from_row_major(p, c, mt_data);
        let r1 = eci_pci(&m, 20_000, 1e-13).expect("m");
        let r2 = eci_pci(&mt, 20_000, 1e-13).expect("mt");
        assert_abs_diff_eq!(r1.eci_eigenvalue, r2.eci_eigenvalue, epsilon = 1e-12);
        for (a, b) in r2.eci.iter().zip(&r1.pci) {
            assert_abs_diff_eq!(*a, -*b, epsilon = 1e-11);
        }
        for (a, b) in r2.pci.iter().zip(&r1.eci) {
            assert_abs_diff_eq!(*a, -*b, epsilon = 1e-11);
        }

        // Biregular J_5 - I_5: repeated lambda2 = 1/16, negative singular value -1/4 on 1^perp
        let n = 5;
        let mut j_minus_i = vec![1.0; n * n];
        for i in 0..n {
            j_minus_i[i * n + i] = 0.0;
        }
        let m_reg = Matrix::from_row_major(n, n, j_minus_i);
        let res_reg = eci_pci(&m_reg, 20_000, 1e-13).expect("biregular defined");
        assert!(res_reg.eci_converged && res_reg.pci_converged);
        assert_abs_diff_eq!(res_reg.eci_eigenvalue, 1.0 / 16.0, epsilon = 1e-13);
        assert_abs_diff_eq!(res_reg.pci_eigenvalue, 1.0 / 16.0, epsilon = 1e-13);
        assert_abs_diff_eq!(corr(&res_reg.pci, &avg_exporter_eci(&m_reg, &res_reg)), 1.0, epsilon = 1e-12);

        // Nearly rank-1: all ones except single 0 -> exact lambda2 = 1 / n^2
        let mut near_r1 = vec![1.0; 100];
        near_r1[0] = 0.0;
        let res_nr1 = eci_pci(&Matrix::from_row_major(10, 10, near_r1), 20_000, 1e-13).expect("defined");
        assert!(res_nr1.eci_converged && res_nr1.pci_converged);
        assert_abs_diff_eq!(res_nr1.eci_eigenvalue, 0.01, epsilon = 1e-13);
        assert_abs_diff_eq!(res_nr1.pci_eigenvalue, 0.01, epsilon = 1e-13);
    }

    #[test]
    fn overflowing_degree_sums_return_none() {
        let m = Matrix::from_row_major(
            4,
            4,
            vec![
                1e308, 1e308, 0.0, 0.0,
                1e308, 0.0, 1e308, 0.0,
                0.0, 1e308, 1e308, 0.0,
                0.0, 0.0, 1e308, 1e308,
            ],
        );
        assert!(eci_pci(&m, 1000, 1e-12).is_none());
    }

    #[test]
    fn zscore_and_corr_handle_overflowing_means_and_opposite_sign_extremes() {
        // Opposite-sign values near +/-f64::MAX where (x - mean) overflows without halving
        let v_opp = vec![-1.5e308, 1.5e308, 1.5e308];
        let z = zscore(&v_opp).expect("opposite-sign extreme vector should z-score");
        let inv_sqrt2 = 0.5_f64.sqrt();
        assert_abs_diff_eq!(z[0], -2.0_f64.sqrt(), epsilon = 1e-12);
        assert_abs_diff_eq!(z[1], inv_sqrt2, epsilon = 1e-12);
        assert_abs_diff_eq!(z[2], inv_sqrt2, epsilon = 1e-12);
        assert_abs_diff_eq!(corr(&v_opp, &[-1.0, 1.0, 1.0]), 1.0, epsilon = 1e-12);

        // Overflowing raw sum in corr() (1e308 + 1e308 > f64::MAX) must use safe_mean
        let v_sum_ovf = vec![1e308, 1e308, 0.0];
        assert_abs_diff_eq!(corr(&v_sum_ovf, &[1.0, 1.0, 0.0]), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(corr(&[1.0, 1.0, 0.0], &v_sum_ovf), 1.0, epsilon = 1e-12);
    }
}
