"""Reproducible speed comparison: hidalgo vs the NumPy np.linalg.eig path that
TradeWeave's complexity ingestion uses. Run from the project venv with the
TradeWeave parquet available (set HIDALGO_TRADEWEAVE_DATA or default
~/tradeweave/data/parquet)."""

import os
import pathlib
import sys
import time

import duckdb
import hidalgo
import numpy as np


def numpy_path(rca_mat: np.ndarray):
    m = (rca_mat >= 1.0).astype(float)
    kc = m.sum(1)
    kp = m.sum(0)
    keepc = kc > 0
    keepp = kp > 0
    mk = m[keepc][:, keepp]
    kck = kc[keepc]
    kpp = kp[keepp]
    wc, _ = np.linalg.eig((mk / kck[:, None]) @ (mk / kpp[None, :]).T)  # ECI
    wp, _ = np.linalg.eig((mk / kpp[None, :]).T @ (mk / kck[:, None]))  # PCI (big)
    co = m.T @ m
    den = np.maximum.outer(kp, kp)
    phi = np.divide(co, den, out=np.zeros_like(co), where=den > 0)  # proximity
    return wc, wp, phi


def main() -> None:
    default_dir = pathlib.Path.home() / "tradeweave" / "data" / "parquet"
    dd = pathlib.Path(os.environ.get("HIDALGO_TRADEWEAVE_DATA", str(default_dir)))
    if not (dd / "rca_matrix").exists():
        print(
            f"TradeWeave parquet not found at {dd}; set HIDALGO_TRADEWEAVE_DATA",
            file=sys.stderr,
        )
        sys.exit(1)

    con = duckdb.connect()
    rca_glob = f"{dd}/rca_matrix/**/*.parquet"
    year = con.execute(f"SELECT max(year) FROM read_parquet('{rca_glob}')").fetchone()[0]
    rca_df = con.execute(
        f"SELECT country_code, product_code, rca FROM read_parquet('{rca_glob}') "
        f"WHERE year={year} AND rca IS NOT NULL"
    ).df()
    con.close()

    countries = sorted(rca_df.country_code.unique())
    products = sorted(rca_df.product_code.unique())
    ci = {c: i for i, c in enumerate(countries)}
    pj = {p: j for j, p in enumerate(products)}
    rca_mat = np.zeros((len(countries), len(products)), dtype=np.float64)
    for cc, pc, v in rca_df.itertuples(index=False):
        rca_mat[ci[cc], pj[pc]] = v
    print(f"year={year}  matrix = {rca_mat.shape[0]} countries x {rca_mat.shape[1]} products")

    t0 = time.perf_counter()
    numpy_path(rca_mat)
    t_np = time.perf_counter() - t0

    t0 = time.perf_counter()
    hidalgo.bundle_from_rca(rca_mat, 1.0)
    t_rs = time.perf_counter() - t0

    print(f"numpy  (ECI eig + PCI eig + proximity)         : {t_np * 1000:9.1f} ms")
    print(f"hidalgo (ECI + PCI + proximity + density)      : {t_rs * 1000:9.1f} ms")
    print(f"speedup: {t_np / t_rs:.1f}x  (hidalgo also computes density; numpy path does not)")


if __name__ == "__main__":
    main()
