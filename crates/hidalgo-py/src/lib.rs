// pyo3's PyResult<T> triggers useless_conversion on the implicit PyErr coercion; suppress here.
#![allow(clippy::useless_conversion)]

use hidalgo_core::matrix::Matrix;
use hidalgo_core::rca::rca as core_rca; // `rca` is a module; import the fn explicitly
use hidalgo_core::{bundle_from_exports, bundle_from_m, bundle_from_rca, Bundle};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn to_matrix(arr: &PyReadonlyArray2<f64>) -> Matrix {
    let a = arr.as_array();
    let (rows, cols) = (a.nrows(), a.ncols());
    if let Some(slice) = a.as_slice() {
        return Matrix::from_row_major(rows, cols, slice.to_vec());
    }
    let mut data = Vec::with_capacity(rows * cols);
    for i in 0..rows {
        for j in 0..cols {
            data.push(a[[i, j]]);
        }
    }
    Matrix::from_row_major(rows, cols, data)
}

fn validate_exports(m: &Matrix) -> PyResult<()> {
    if m.data.iter().all(|&v| v.is_finite() && v >= 0.0) {
        Ok(())
    } else {
        Err(PyValueError::new_err("exports must be finite and non-negative"))
    }
}

fn validate_binary_m(m: &Matrix) -> PyResult<()> {
    if m.data.iter().all(|&v| v == 0.0 || v == 1.0) {
        Ok(())
    } else {
        Err(PyValueError::new_err("m must contain only binary 0/1 values"))
    }
}

fn validate_threshold(threshold: f64) -> PyResult<()> {
    if threshold.is_finite() {
        Ok(())
    } else {
        Err(PyValueError::new_err("threshold must be finite"))
    }
}

fn validate_tol(tol: f64) -> PyResult<()> {
    if tol.is_finite() && tol > 0.0 {
        Ok(())
    } else {
        Err(PyValueError::new_err("tol must be finite and positive"))
    }
}

fn mat_to_py<'py>(py: Python<'py>, m: &Matrix) -> Bound<'py, PyArray2<f64>> {
    Array2::from_shape_vec((m.rows, m.cols), m.data.clone())
        .unwrap()
        .into_pyarray(py)
}

fn bundle_to_dict<'py>(py: Python<'py>, b: &Bundle) -> PyResult<Bound<'py, PyDict>> {
    let cx = &b.complexity;
    let out = PyDict::new(py);
    out.set_item("eci", cx.eci.clone().into_pyarray(py))?;
    out.set_item("pci", cx.pci.clone().into_pyarray(py))?;
    out.set_item("diversity", cx.diversity.clone().into_pyarray(py))?;
    out.set_item("ubiquity", cx.ubiquity.clone().into_pyarray(py))?;
    out.set_item(
        "kept_countries",
        cx.kept_countries.iter().map(|&x| x as i64).collect::<Vec<_>>().into_pyarray(py),
    )?;
    out.set_item(
        "kept_products",
        cx.kept_products.iter().map(|&x| x as i64).collect::<Vec<_>>().into_pyarray(py),
    )?;
    out.set_item("proximity", mat_to_py(py, &b.proximity))?;
    out.set_item("density", mat_to_py(py, &b.density))?;
    out.set_item("eci_converged", cx.eci_converged)?;
    out.set_item("pci_converged", cx.pci_converged)?;
    out.set_item("eci_residual", cx.eci_residual)?;
    out.set_item("pci_residual", cx.pci_residual)?;
    out.set_item("eci_eigenvalue", cx.eci_eigenvalue)?;
    out.set_item("pci_eigenvalue", cx.pci_eigenvalue)?;
    Ok(out)
}

#[pyfunction]
fn rca<'py>(py: Python<'py>, exports: PyReadonlyArray2<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mat = to_matrix(&exports);
    validate_exports(&mat)?;
    let out = py.detach(|| core_rca(&mat));
    Ok(mat_to_py(py, &out))
}

#[pyfunction]
#[pyo3(signature = (exports, threshold=1.0, max_iters=100000, tol=1e-12))]
fn bundle_from_exports_py<'py>(
    py: Python<'py>,
    exports: PyReadonlyArray2<f64>,
    threshold: f64,
    max_iters: usize,
    tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let mat = to_matrix(&exports);
    validate_exports(&mat)?;
    validate_threshold(threshold)?;
    validate_tol(tol)?;
    let b = py
        .detach(|| bundle_from_exports(&mat, threshold, max_iters, tol))
        .ok_or_else(|| PyValueError::new_err("complexity undefined for input"))?;
    bundle_to_dict(py, &b)
}

#[pyfunction]
#[pyo3(signature = (rca, threshold=1.0, max_iters=100000, tol=1e-12))]
fn bundle_from_rca_py<'py>(
    py: Python<'py>,
    rca: PyReadonlyArray2<f64>,
    threshold: f64,
    max_iters: usize,
    tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let mat = to_matrix(&rca);
    validate_threshold(threshold)?;
    validate_tol(tol)?;
    let b = py
        .detach(|| bundle_from_rca(&mat, threshold, max_iters, tol))
        .ok_or_else(|| PyValueError::new_err("complexity undefined for input"))?;
    bundle_to_dict(py, &b)
}

#[pyfunction]
#[pyo3(signature = (m, max_iters=100000, tol=1e-12))]
fn bundle_from_m_py<'py>(
    py: Python<'py>,
    m: PyReadonlyArray2<f64>,
    max_iters: usize,
    tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let mat = to_matrix(&m);
    validate_binary_m(&mat)?;
    validate_tol(tol)?;
    let b = py
        .detach(|| bundle_from_m(&mat, max_iters, tol))
        .ok_or_else(|| PyValueError::new_err("complexity undefined for input"))?;
    bundle_to_dict(py, &b)
}

#[pymodule]
fn _hidalgo(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rca, m)?)?;
    m.add_function(wrap_pyfunction!(bundle_from_exports_py, m)?)?;
    m.add_function(wrap_pyfunction!(bundle_from_rca_py, m)?)?;
    m.add_function(wrap_pyfunction!(bundle_from_m_py, m)?)?;
    Ok(())
}
