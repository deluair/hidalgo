//! Product proximity (Hidalgo et al. 2007) and density.

use crate::matrix::Matrix;
use rayon::prelude::*;

/// Product proximity: phi[a,b] = (sum_c M[c,a] M[c,b]) / max(kp[a], kp[b]).
/// Symmetric P x P; diagonal is 1 where kp > 0 (0 where kp == 0). Parallel
/// over output rows; rayon preserves order for indexed parallel iterators, so
/// output is deterministic.
pub fn proximity(m: &Matrix, kp: &[f64]) -> Matrix {
    let (c, p) = (m.rows, m.cols);
    assert_eq!(kp.len(), p, "proximity: len(kp) must equal m.cols");
    let data: Vec<f64> = (0..p)
        .into_par_iter()
        .flat_map_iter(|a| {
            let mut rowout = vec![0.0f64; p];
            for ci in 0..c {
                let mca = m.get(ci, a);
                if mca == 0.0 {
                    continue;
                }
                let crow = m.row(ci);
                for b in 0..p {
                    rowout[b] += mca * crow[b];
                }
            }
            for b in 0..p {
                rowout[b] = if kp[a].is_finite()
                    && kp[b].is_finite()
                    && kp[a] > 0.0
                    && kp[b] > 0.0
                {
                    rowout[b] / kp[a].max(kp[b])
                } else {
                    0.0
                };
            }
            rowout.into_iter()
        })
        .collect();
    Matrix::from_row_major(p, p, data)
}

/// Density: density[c,p] = (sum_p' M[c,p'] phi[p',p]) / (sum_p' phi[p',p]).
///
/// For symmetric `phi`, column sums `sum_p' phi[p',p]` equal row sums
/// `sum_p' phi[p,p']`; summing by column guarantees exact normalization in
/// `[0, 1]` for binary `M` even if a non-symmetric `phi` is supplied directly.
pub fn density(m: &Matrix, phi: &Matrix) -> Matrix {
    let (c, p) = (m.rows, m.cols);
    assert_eq!(phi.rows, p, "density: phi.rows must equal m.cols");
    assert_eq!(phi.cols, p, "density: phi.cols must equal m.cols");
    let phi_colsum: Vec<f64> = (0..p)
        .map(|pj| (0..p).map(|pp| phi.get(pp, pj)).sum())
        .collect();
    let data: Vec<f64> = (0..c)
        .into_par_iter()
        .flat_map_iter(|ci| {
            let crow = m.row(ci);
            let mut out = vec![0.0f64; p];
            #[allow(clippy::needless_range_loop)] // pp used as arg to phi.row(pp); continue branch makes zip awkward
            for pp in 0..p {
                let mcpp = crow[pp];
                if mcpp == 0.0 {
                    continue;
                }
                let phirow = phi.row(pp);
                for pj in 0..p {
                    out[pj] += mcpp * phirow[pj];
                }
            }
            for pj in 0..p {
                out[pj] = if phi_colsum[pj].is_finite() && phi_colsum[pj] > 0.0 {
                    out[pj] / phi_colsum[pj]
                } else {
                    0.0
                };
            }
            out.into_iter()
        })
        .collect();
    Matrix::from_row_major(c, p, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn proximity_small() {
        // 3 countries x 2 products.
        // M = [[1,1],[1,0],[0,1]] -> kp = [2,2]; co[0,1] = 1 (only country 0 has both)
        // phi[0,1] = 1 / max(2,2) = 0.5 ; diagonal = 1
        let m = Matrix::from_row_major(3, 2, vec![1., 1., 1., 0., 0., 1.]);
        let kp = vec![2.0, 2.0];
        let phi = proximity(&m, &kp);
        assert_abs_diff_eq!(phi.get(0, 0), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(phi.get(0, 1), 0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(phi.get(1, 0), 0.5, epsilon = 1e-12);
    }

    #[test]
    fn density_small() {
        let m = Matrix::from_row_major(3, 2, vec![1., 1., 1., 0., 0., 1.]);
        let kp = vec![2.0, 2.0];
        let phi = proximity(&m, &kp);
        let d = density(&m, &phi);
        // country 1 has M=[1,0]; density for product1 (target j=1):
        //   num = M[1,0]*phi[0,1] + M[1,1]*phi[1,1] = 1*0.5 + 0*1 = 0.5
        //   denom = phi_colsum[1] = phi[0,1]+phi[1,1] = 0.5+1 = 1.5
        //   density[1,1] = 0.5/1.5 = 1/3
        assert_abs_diff_eq!(d.get(1, 1), 1.0 / 3.0, epsilon = 1e-12);
    }

    #[test]
    fn proximity_and_density_invariants_with_zero_rows_and_cols() {
        // Country 0 exports all exported products; country 3 exports nothing.
        // Product 3 is unexported (kp[3] == 0).
        let m = Matrix::from_row_major(
            4,
            4,
            vec![
                1., 1., 1., 0.,
                1., 1., 0., 0.,
                0., 1., 1., 0.,
                0., 0., 0., 0.,
            ],
        );
        let kp = vec![2.0, 3.0, 2.0, 0.0];
        let phi = proximity(&m, &kp);

        // Exact bit-for-bit symmetry and [0, 1] bounds
        for (a, &kpa) in kp.iter().enumerate() {
            for b in 0..4 {
                assert_eq!(phi.get(a, b), phi.get(b, a));
                assert!(phi.get(a, b) >= 0.0 && phi.get(a, b) <= 1.0);
            }
            if kpa > 0.0 {
                assert_abs_diff_eq!(phi.get(a, a), 1.0, epsilon = 1e-12);
            } else {
                assert_eq!(phi.get(a, a), 0.0);
                for b in 0..4 {
                    assert_eq!(phi.get(a, b), 0.0);
                    assert_eq!(phi.get(b, a), 0.0);
                }
            }
        }

        let d = density(&m, &phi);
        for ci in 0..4 {
            for pj in 0..4 {
                assert!(d.get(ci, pj) >= 0.0 && d.get(ci, pj) <= 1.0 + 1e-15);
            }
        }
        // Full-basket country 0 has density 1.0 on all exported products, 0 on unexported
        for pj in 0..3 {
            assert_abs_diff_eq!(d.get(0, pj), 1.0, epsilon = 1e-12);
        }
        assert_eq!(d.get(0, 3), 0.0);
        // Zero-diversity country 3 has density 0.0 everywhere
        assert_eq!(d.row(3), &[0.0, 0.0, 0.0, 0.0]);
        // Unexported product 3 has density 0.0 for all countries
        for ci in 0..4 {
            assert_eq!(d.get(ci, 3), 0.0);
        }

        // Monotonicity: adding product 2 to country 1 cannot decrease density (fixed phi)
        let mut m_more = m.clone();
        m_more.set(1, 2, 1.0);
        let d_more = density(&m_more, &phi);
        for pj in 0..4 {
            assert!(d_more.get(1, pj) >= d.get(1, pj) - 1e-15);
        }
    }

    #[test]
    fn proximity_and_density_handle_empty_and_nonfinite_inputs() {
        for (c, p) in [(0, 0), (0, 3), (3, 0)] {
            let m = Matrix::zeros(c, p);
            let kp = vec![0.0; p];
            let phi = proximity(&m, &kp);
            assert_eq!((phi.rows, phi.cols), (p, p));
            let d = density(&m, &phi);
            assert_eq!((d.rows, d.cols), (c, p));
        }

        // Non-finite kp entries must yield 0.0 rather than NaN or using the other finite bound
        let m = Matrix::from_row_major(2, 2, vec![1.0, 1.0, 1.0, 0.0]);
        let phi = proximity(&m, &[f64::NAN, 1.0]);
        assert!(phi.data.iter().all(|v| v.is_finite()));
        assert_eq!(phi.get(0, 0), 0.0);
        assert_eq!(phi.get(0, 1), 0.0);
        assert_eq!(phi.get(1, 0), 0.0);
        assert_abs_diff_eq!(phi.get(1, 1), 1.0, epsilon = 1e-12);

        // Non-finite phi column sum produces 0.0 density for that product, never NaN
        let phi_bad = Matrix::from_row_major(2, 2, vec![f64::INFINITY, 0.5, 0.5, 1.0]);
        let d_bad = density(&m, &phi_bad);
        assert!(d_bad.data.iter().all(|v| v.is_finite()));
        assert_eq!(d_bad.get(0, 0), 0.0);
        assert_eq!(d_bad.get(1, 0), 0.0);
    }

    #[test]
    fn proximity_rejects_negative_ubiquity_entries() {
        // Negative ubiquity is undefined and must zero out that product's row/col
        // rather than dividing by the other product's positive ubiquity.
        let m = Matrix::from_row_major(2, 2, vec![1.0, 1.0, 0.0, 1.0]);
        let phi = proximity(&m, &[-1.0, 2.0]);
        assert_eq!(phi.get(0, 0), 0.0);
        assert_eq!(phi.get(0, 1), 0.0);
        assert_eq!(phi.get(1, 0), 0.0);
        assert_abs_diff_eq!(phi.get(1, 1), 1.0, epsilon = 1e-12);
    }
}
