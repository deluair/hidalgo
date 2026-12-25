//! Balassa RCA and binarization to the specialization matrix M.

use crate::matrix::Matrix;

/// Exact IEEE-754 decomposition of a finite positive `f64` into `(m, e)` with
/// `x == m * 2^e` and `m in [1.0, 2.0)`. Preserves all 53 mantissa bits,
/// including subnormals (`x < f64::MIN_POSITIVE`).
#[inline]
fn frexp_pos(x: f64) -> (f64, i32) {
    debug_assert!(x.is_finite() && x > 0.0);
    let (norm_x, bias_adj) = if x < f64::MIN_POSITIVE {
        (x * 2.0_f64.powi(64), -64)
    } else {
        (x, 0)
    };
    let bits = norm_x.to_bits();
    let exp = (((bits >> 52) & 0x7ff) as i32) - 1023 + bias_adj;
    let mant_bits = (bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52);
    (f64::from_bits(mant_bits), exp)
}

/// Exact scaling `x * 2^exp` without intermediate `2^exp` overflow/underflow
/// even when `|exp| > 1022`.
#[inline]
fn scale_pow2(mut x: f64, mut exp: i32) -> f64 {
    while exp > 512 {
        x *= 2.0_f64.powi(512);
        exp -= 512;
        if !x.is_finite() {
            return x;
        }
    }
    while exp < -512 {
        x *= 2.0_f64.powi(-512);
        exp += 512;
        if x == 0.0 {
            return 0.0;
        }
    }
    x * 2.0_f64.powi(exp)
}

/// Balassa (1965) RCA on an exports matrix (rows = countries, cols = products).
///
/// Non-finite or negative entries are treated as zero exports so a single
/// malformed cell cannot poison world totals or shares; zero-export countries
/// and unexported products produce zero rows/columns with no division by zero.
///
/// Scale-invariant across the full `f64` dynamic range: ordinary export
/// magnitudes (`[1e-140, 1e140]`) take the zero-overhead fast path, while
/// extreme or wide-dynamic-range matrices (even spanning `1e308` and `1e-320`
/// in the same matrix) decompose per-row, per-column, and global totals into
/// exact IEEE-754 mantissa + binary-exponent pairs so no intermediate sum or
/// share can overflow or underflow.
pub fn rca(exports: &Matrix) -> Matrix {
    let (c, p) = (exports.rows, exports.cols);
    let mut out = Matrix::zeros(c, p);
    if c == 0 || p == 0 {
        return out;
    }

    let mut max_val = 0.0f64;
    let mut min_pos = f64::INFINITY;
    for &raw in &exports.data {
        if raw.is_finite() && raw > 0.0 {
            if raw > max_val {
                max_val = raw;
            }
            if raw < min_pos {
                min_pos = raw;
            }
        }
    }
    if max_val == 0.0 {
        return out;
    }

    // Fast path: all positive entries sit comfortably inside normal f64 range
    // so sums and ratios cannot overflow or underflow.
    if max_val <= 1e140 && min_pos >= 1e-140 {
        let mut country_tot = vec![0.0; c];
        let mut product_tot = vec![0.0; p];
        for (i, ct_slot) in country_tot.iter_mut().enumerate() {
            let row = exports.row(i);
            let mut row_sum = 0.0;
            for (acc, &raw) in product_tot.iter_mut().zip(row) {
                if raw.is_finite() && raw > 0.0 {
                    row_sum += raw;
                    *acc += raw;
                }
            }
            *ct_slot = row_sum;
        }

        let total: f64 = country_tot.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return out;
        }

        let product_share: Vec<f64> = product_tot.iter().map(|&pt| pt / total).collect();
        for (i, &ct) in country_tot.iter().enumerate() {
            if ct <= 0.0 {
                continue;
            }
            let row = exports.row(i);
            for (j, (&raw, &den)) in row.iter().zip(&product_share).enumerate() {
                if den > 0.0 && raw.is_finite() && raw > 0.0 {
                    out.set(i, j, (raw / ct) / den);
                }
            }
        }
        return out;
    }

    // Extreme-scale / wide-dynamic-range path: exact per-row, per-column, and
    // global binary-exponent normalization preserves all 53 mantissa bits.
    let mut row_max = vec![0.0f64; c];
    let mut col_max = vec![0.0f64; p];
    for (i, rm) in row_max.iter_mut().enumerate() {
        let row = exports.row(i);
        let mut r_best = 0.0f64;
        for (cm, &raw) in col_max.iter_mut().zip(row) {
            if raw.is_finite() && raw > 0.0 {
                if raw > r_best {
                    r_best = raw;
                }
                if raw > *cm {
                    *cm = raw;
                }
            }
        }
        *rm = r_best;
    }

    let r_exp: Vec<i32> =
        row_max.iter().map(|&v| if v > 0.0 { frexp_pos(v).1 } else { 0 }).collect();
    let c_exp: Vec<i32> =
        col_max.iter().map(|&v| if v > 0.0 { frexp_pos(v).1 } else { 0 }).collect();
    let g_exp = frexp_pos(max_val).1;

    let mut row_sum_norm = vec![0.0f64; c];
    let mut col_sum_norm = vec![0.0f64; p];
    for i in 0..c {
        if row_max[i] == 0.0 {
            continue;
        }
        let re = r_exp[i];
        let row = exports.row(i);
        let mut r_acc = 0.0f64;
        for (j, &raw) in row.iter().enumerate() {
            if raw.is_finite() && raw > 0.0 {
                r_acc += scale_pow2(raw, -re);
                col_sum_norm[j] += scale_pow2(raw, -c_exp[j]);
            }
        }
        row_sum_norm[i] = r_acc;
    }

    let mut total_norm = 0.0f64;
    for i in 0..c {
        if row_max[i] > 0.0 {
            total_norm += scale_pow2(row_sum_norm[i], r_exp[i] - g_exp);
        }
    }
    if !total_norm.is_finite() || total_norm <= 0.0 {
        return out;
    }

    for i in 0..c {
        if row_max[i] == 0.0 {
            continue;
        }
        let rs = row_sum_norm[i];
        let re = r_exp[i];
        let row = exports.row(i);
        for (j, &raw) in row.iter().enumerate() {
            if col_max[j] == 0.0 || !raw.is_finite() || raw <= 0.0 {
                continue;
            }
            let (x_norm, x_exp) = frexp_pos(raw);
            let mant = (x_norm * total_norm) / (rs * col_sum_norm[j]);
            let exp = (x_exp - c_exp[j]) + (g_exp - re);
            out.set(i, j, scale_pow2(mant, exp));
        }
    }
    out
}

/// M_cp = 1.0 where rca is finite and >= threshold, else 0.0.
///
/// Non-finite values (NaN, +Inf, -Inf) map to 0.0, matching the convention
/// that undefined or singular RCA cells never indicate comparative advantage.
pub fn binarize(rca: &Matrix, threshold: f64) -> Matrix {
    let data = if threshold.is_finite() {
        rca.data
            .iter()
            .map(|&v| if v.is_finite() && v >= threshold { 1.0 } else { 0.0 })
            .collect()
    } else {
        vec![0.0; rca.data.len()]
    };
    Matrix::from_row_major(rca.rows, rca.cols, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn rca_two_by_two() {
        // exports: A=[10,0], B=[0,10]. total=20.
        // country tot: A=10, B=10. product tot: p0=10, p1=10.
        // RCA[A,p0] = (10/10)/(10/20) = 1 / 0.5 = 2.0
        // RCA[A,p1] = (0/10)/(10/20)  = 0
        let ex = Matrix::from_row_major(2, 2, vec![10., 0., 0., 10.]);
        let r = rca(&ex);
        assert_abs_diff_eq!(r.get(0, 0), 2.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r.get(0, 1), 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r.get(1, 1), 2.0, epsilon = 1e-12);
    }

    #[test]
    fn rca_zero_country_row_is_zero() {
        let ex = Matrix::from_row_major(2, 2, vec![0., 0., 5., 5.]);
        let r = rca(&ex);
        assert_eq!(r.row(0), &[0.0, 0.0]);
    }

    #[test]
    fn rca_zero_product_col_is_zero() {
        // product 1 never exported -> column stays 0, no div-by-zero
        let ex = Matrix::from_row_major(2, 2, vec![5., 0., 5., 0.]);
        let r = rca(&ex);
        assert_eq!(r.get(0, 1), 0.0);
        assert_eq!(r.get(1, 1), 0.0);
    }

    #[test]
    fn rca_scale_invariance_and_accounting_identities() {
        // Balassa RCA is homogeneous of degree 0 in export units and satisfies
        // both weighted-average identities:
        //   sum_p (X_p / X) RCA_cp = 1  for every exporting country c
        //   sum_c (X_c / X) RCA_cp = 1  for every exported product p
        let raw = vec![
            120.0, 35.0, 0.0, 15.0,
            40.0, 200.0, 80.0, 0.0,
            10.0, 15.0, 300.0, 95.0,
        ];
        let ex = Matrix::from_row_major(3, 4, raw.clone());
        let scaled = Matrix::from_row_major(3, 4, raw.iter().map(|&v| v * 1e6).collect());
        let r1 = rca(&ex);
        let r2 = rca(&scaled);
        for (a, b) in r1.data.iter().zip(&r2.data) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-12);
        }

        let total: f64 = raw.iter().sum();
        let country_tot: Vec<f64> = (0..3).map(|i| ex.row(i).iter().sum()).collect();
        let product_tot: Vec<f64> = (0..4)
            .map(|j| (0..3).map(|i| ex.get(i, j)).sum())
            .collect();

        for i in 0..3 {
            let weighted: f64 = (0..4)
                .map(|j| (product_tot[j] / total) * r1.get(i, j))
                .sum();
            assert_abs_diff_eq!(weighted, 1.0, epsilon = 1e-12);
        }
        for (j, &pt) in product_tot.iter().enumerate() {
            assert!(pt > 0.0);
            let weighted: f64 = (0..3)
                .map(|i| (country_tot[i] / total) * r1.get(i, j))
                .sum();
            assert_abs_diff_eq!(weighted, 1.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn rca_ignores_nan_inf_and_negative_without_poisoning() {
        let ex = Matrix::from_row_major(2, 2, vec![10.0, f64::NAN, -5.0, 10.0]);
        let r = rca(&ex);
        assert!(r.data.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert_abs_diff_eq!(r.get(0, 0), 2.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r.get(0, 1), 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r.get(1, 0), 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r.get(1, 1), 2.0, epsilon = 1e-12);

        let ex_inf = Matrix::from_row_major(2, 2, vec![f64::INFINITY, 10.0, 10.0, 0.0]);
        let r_inf = rca(&ex_inf);
        assert!(r_inf.data.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert_abs_diff_eq!(r_inf.get(0, 1), 2.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r_inf.get(1, 0), 2.0, epsilon = 1e-12);
    }

    #[test]
    fn binarize_threshold_and_non_finite() {
        let r = Matrix::from_row_major(
            1,
            6,
            vec![0.99, 1.0, 2.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
        );
        let m = binarize(&r, 1.0);
        assert_eq!(m.row(0), &[0.0, 1.0, 1.0, 0.0, 0.0, 0.0]);

        let m_nan_thresh = binarize(&r, f64::NAN);
        assert_eq!(m_nan_thresh.row(0), &[0.0; 6]);
    }

    #[test]
    fn rca_extreme_scales_wide_dynamic_range_and_empty_dims() {
        // Near f64::MAX: raw sums would overflow to Inf without power-of-two rescaling
        let ex_huge = Matrix::from_row_major(2, 2, vec![1e308, 0.0, 0.0, 1e308]);
        let r_huge = rca(&ex_huge);
        assert_abs_diff_eq!(r_huge.get(0, 0), 2.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r_huge.get(0, 1), 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r_huge.get(1, 1), 2.0, epsilon = 1e-12);

        // Subnormal scale near f64::MIN_POSITIVE
        let ex_tiny = Matrix::from_row_major(2, 2, vec![1e-320, 0.0, 0.0, 1e-320]);
        let r_tiny = rca(&ex_tiny);
        assert_abs_diff_eq!(r_tiny.get(0, 0), 2.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r_tiny.get(1, 1), 2.0, epsilon = 1e-12);

        // 350 orders of magnitude span: pt/total underflows to 0.0, but true RCA is 2.0
        for (big, small) in [(1e150, 1e-200), (1e200, 1e-150)] {
            let ex_wide = Matrix::from_row_major(2, 2, vec![big, small, big, 0.0]);
            let r_wide = rca(&ex_wide);
            assert_abs_diff_eq!(r_wide.get(0, 0), 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(r_wide.get(0, 1), 2.0, epsilon = 1e-12);
            assert_abs_diff_eq!(r_wide.get(1, 0), 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(r_wide.get(1, 1), 0.0, epsilon = 1e-12);
        }

        // Empty dimensions and all-zero matrices
        for (rows, cols) in [(0, 0), (0, 4), (4, 0), (3, 3)] {
            let r = rca(&Matrix::zeros(rows, cols));
            assert_eq!((r.rows, r.cols), (rows, cols));
            assert!(r.data.iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn rca_full_f64_dynamic_range_600_orders_no_underflow() {
        // Regression: global 2^-512 scaling when max_val > 1e150 previously
        // underflowed tiny entries (e.g. 1e-180) to 0.0 before summing,
        // silently collapsing true RCA = 2.0 to 0.0.
        for (big, small) in [
            (1e151, 1e-180),
            (1e200, 1e-180),
            (1e308, 1e-300),
            (1e308, 1e-320),
        ] {
            let ex = Matrix::from_row_major(2, 2, vec![big, small, big, 0.0]);
            let r = rca(&ex);
            assert_abs_diff_eq!(r.get(0, 0), 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(r.get(0, 1), 2.0, epsilon = 1e-12);
            assert_abs_diff_eq!(r.get(1, 0), 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(r.get(1, 1), 0.0, epsilon = 1e-12);
        }

        // Tiny country exporting a mainstream product in a huge world:
        // country 1 has 100% of its basket in product 0 while product 0 is 50%
        // of world exports -> exact RCA[1, 0] == 2.0 across 608 orders of magnitude.
        let ex_tiny_c = Matrix::from_row_major(2, 2, vec![1e308, 1e308, 1e-300, 0.0]);
        let r_tiny_c = rca(&ex_tiny_c);
        assert_abs_diff_eq!(r_tiny_c.get(0, 0), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r_tiny_c.get(0, 1), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r_tiny_c.get(1, 0), 2.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r_tiny_c.get(1, 1), 0.0, epsilon = 1e-12);

        // Verify exact frexp_pos / scale_pow2 roundtrip across subnormals & MAX
        for x in [f64::from_bits(1), 1e-320, f64::MIN_POSITIVE, 1.0, 1e150, f64::MAX] {
            let (m, e) = frexp_pos(x);
            assert!((1.0..2.0).contains(&m));
            assert_eq!(scale_pow2(m, e), x);
        }
    }
}
