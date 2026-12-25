pub mod matrix;
pub mod rca;
pub mod eig;
pub mod complexity;
pub mod proximity;
#[cfg(test)]
mod testutil;

/// Full result of the complexity pipeline from a binary M.
pub struct Bundle {
    pub complexity: complexity::ComplexityResult,
    pub proximity: matrix::Matrix,
    pub density: matrix::Matrix,
}

/// Run the whole pipeline from a binary specialization matrix M (`0.0` / `1.0`).
///
/// Returns `None` if `m` contains non-binary, negative, or non-finite entries,
/// or if complexity is undefined for the input (fewer than 3 diversified
/// countries or 3 exported products, rank-1 matrix, or zero variance).
pub fn bundle_from_m(m: &matrix::Matrix, max_iters: usize, tol: f64) -> Option<Bundle> {
    if !m.data.iter().all(|&v| v == 0.0 || v == 1.0) {
        return None;
    }
    let complexity = complexity::eci_pci(m, max_iters, tol)?;
    let phi = proximity::proximity(m, &complexity.ubiquity);
    let dens = proximity::density(m, &phi);
    Some(Bundle { complexity, proximity: phi, density: dens })
}

/// Run from an RCA matrix: binarize at `threshold`, then `bundle_from_m`.
pub fn bundle_from_rca(rca_mat: &matrix::Matrix, threshold: f64, max_iters: usize, tol: f64) -> Option<Bundle> {
    if !threshold.is_finite() {
        return None;
    }
    let m = rca::binarize(rca_mat, threshold);
    bundle_from_m(&m, max_iters, tol)
}

/// Run from raw exports: RCA -> binarize -> bundle.
pub fn bundle_from_exports(exports: &matrix::Matrix, threshold: f64, max_iters: usize, tol: f64) -> Option<Bundle> {
    let r = rca::rca(exports);
    bundle_from_rca(&r, threshold, max_iters, tol)
}

#[cfg(test)]
mod bundle_tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn bundle_runs_end_to_end() {
        let c = 6;
        let p = 6;
        let mut data = vec![0.0; c * p];
        for i in 0..c {
            for j in 0..=i {
                data[i * p + j] = 1.0;
            }
        }
        let m = matrix::Matrix::from_row_major(c, p, data);
        let b = bundle_from_m(&m, 20000, 1e-13).expect("defined");
        assert_eq!(b.proximity.rows, p);
        assert_eq!(b.density.rows, c);
        assert_eq!(b.complexity.eci.len(), b.complexity.kept_countries.len());
    }

    #[test]
    fn bundle_from_m_rejects_non_binary() {
        let m = matrix::Matrix::from_row_major(
            4,
            4,
            vec![
                2., 1., 1., 0.,
                1., 1., 0., 0.,
                1., 0., 0., 1.,
                0., 0., 1., 1.,
            ],
        );
        assert!(bundle_from_m(&m, 10_000, 1e-12).is_none());
    }

    #[test]
    fn bundle_from_exports_is_unit_scale_invariant() {
        let raw = vec![
            100., 80., 60., 10., 0.,
            90., 70., 5., 0., 0.,
            50., 5., 5., 90., 80.,
            0., 0., 10., 80., 100.,
            10., 60., 70., 0., 5.,
        ];
        let ex1 = matrix::Matrix::from_row_major(5, 5, raw.clone());
        let ex2 = matrix::Matrix::from_row_major(5, 5, raw.iter().map(|&v| v * 1000.0).collect());
        let b1 = bundle_from_exports(&ex1, 1.0, 20_000, 1e-13).expect("b1");
        let b2 = bundle_from_exports(&ex2, 1.0, 20_000, 1e-13).expect("b2");
        assert_eq!(b1.complexity.kept_countries, b2.complexity.kept_countries);
        assert_eq!(b1.complexity.kept_products, b2.complexity.kept_products);
        for (a, b) in b1.complexity.eci.iter().zip(&b2.complexity.eci) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-12);
        }
        for (a, b) in b1.complexity.pci.iter().zip(&b2.complexity.pci) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-12);
        }
    }

    #[test]
    fn bundle_from_rca_treats_nan_and_inf_as_zero_specialization() {
        let rca_clean = matrix::Matrix::from_row_major(
            4,
            4,
            vec![
                0.0, 2.0, 2.0, 0.0,
                2.0, 2.0, 0.0, 0.0,
                2.0, 0.0, 0.0, 2.0,
                0.0, 0.0, 2.0, 2.0,
            ],
        );
        let rca_dirty = matrix::Matrix::from_row_major(
            4,
            4,
            vec![
                f64::INFINITY, 2.0, 2.0, f64::NAN,
                2.0, 2.0, f64::NEG_INFINITY, 0.0,
                2.0, f64::NAN, 0.0, 2.0,
                0.0, 0.0, 2.0, 2.0,
            ],
        );
        let b1 = bundle_from_rca(&rca_clean, 1.0, 20_000, 1e-13).expect("clean");
        let b2 = bundle_from_rca(&rca_dirty, 1.0, 20_000, 1e-13).expect("dirty");
        assert_eq!(b1.complexity.diversity, b2.complexity.diversity);
        assert_eq!(b1.complexity.ubiquity, b2.complexity.ubiquity);
        assert_eq!(b1.complexity.eci, b2.complexity.eci);
        assert_eq!(b1.complexity.pci, b2.complexity.pci);
    }
}
