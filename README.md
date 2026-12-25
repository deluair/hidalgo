# hidalgo

Fast economic-complexity kernels (ECI, PCI, product proximity, density) written in Rust, used from Python. It reproduces the Hidalgo-Hausmann eigenvector method that TradeWeave's data builds use, checked against TradeWeave's published rankings, and on the benchmark in this repository it ran 122x to 152x faster than the NumPy path it replaces (three runs on one machine, 2026-09-07; the method, the machine, and the caveats are in [Performance](#performance-the-measured-numbers)).

Counts and timings marked (2026-09-07) were re-measured on that date against the TradeWeave parquet on the author's laptop. Where an earlier recorded figure did not reproduce, this document reports the new measurement and says so.

If you are an economist and not a programmer: think of this as a very fast research assistant for one specific job. You hand it a country-by-product export table, and it hands back the standard complexity toolkit: revealed comparative advantage (RCA), the binary specialization matrix, the Economic Complexity Index (ECI), the Product Complexity Index (PCI), product proximity, and density. You keep working in Python, exactly as before. The commands you type look the same; only the machinery behind them changed, the way a Stata command would feel identical if its internals were rewritten in a faster language.

## What this is and the problem it solves

Computing complexity metrics on real trade data is numerically expensive in one specific place. The country side is cheap (there are only a couple hundred countries). The product side is not: PCI is defined through a matrix that has one row and one column per product, roughly 6,000 x 6,000 for HS6 trade data. The standard scientific-Python route, NumPy's `np.linalg.eig`, solves that problem by computing *every* eigenvalue and eigenvector of the matrix, all ~6,000 of them, and then throwing away everything except the single eigenvector the method actually needs. That is like estimating every possible regression specification when you only wanted one coefficient. On real data this one step takes about half a minute per year of data, and a full historical rebuild loops over many years.

`hidalgo` replaces that step with a purpose-built calculation engine. It is a Rust "crate" (Rust's word for a code library: a bundle of functions other programs call, with no user interface of its own) plus a thin bridge that makes it callable from Python. It computes only the eigenvector that matters, in parallel, and returns plain NumPy arrays.

The name is for César Hidalgo, co-author of the method it implements (Hidalgo and Hausmann's economic complexity framework and the 2007 product-space proximity measure).

## Why it exists and where it fits

This repository is one piece of a larger personal research platform:

- **TradeWeave** ([tradeweave.org](https://tradeweave.org)) is a trade-analytics platform built on BACI bilateral trade data. Its data-preparation scripts compute RCA, ECI, PCI, and proximity for every year and store the results as parquet files that the website then serves. Its `rca_matrix` parquet tree spans 1996 to 2024, 29 years, and the 2024 slice is 226 countries by 6,266 products (2026-09-07, counted with DuckDB over `data/parquet/rca_matrix/`). Those scripts were the original home of the slow `np.linalg.eig` step; `hidalgo` was built to replace it while reproducing the published rankings.
- **BDPolicyLab** ([bdpolicylab.com](https://bdpolicylab.com)) is named in the design spec as a later consumer for local export-diversification and product-space diagnostics (for empirical context, Bangladesh's FY26 merchandise exports totaled USD 48,001.91M with 80.62% concentrated in RMG [HS 61–62, USD 38,701.15M], per [EPB's Nov 2026 Export Summary](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-epb/2026/11/6a78f529-3b93-4726-8cbe-e59fe4764d0d.xlsx), checked 2026-12-25; under UNGA Resolution `A/RES/81/8` adopted Oct 29, 2026, Bangladesh's LDC graduation was deferred 3 years to **Nov 24, 2029** per the [UN LDC Portal](https://www.un.org/ldcportal/en/content/bangladesh-graduation-status), extending EU Everything But Arms access to ~Nov 24, 2032 under [Regulation (EU) 2026/1395](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=OJ:L_202601395), whose Art. 33 textile safeguard strips post-EBA GSP+ on RMG and makes non-RMG product-space diversification central).

An important architectural point from the design spec: all of this runs *locally*, on the researcher's own machine, during data preparation. The public web server only ever serves precomputed files. So `hidalgo` never runs on the server and the server needs no Rust installed. It is a workshop tool, not a deployed service.

## How it works end to end

```text
exports (C x P) ──► rca() ──► binarize(>= threshold) ──► M (C x P, binary 0/1)
                                                               │
                 ┌─────────────────────────────────────────────┼───────────────────────┐
                 ▼                                             ▼                       ▼
     eci_pci() [matrix-free S_c / S_p              proximity() [M^T M / max(k_p)]   density()
      deflated power iter + SVD dual               parallel P x P symmetric phi     [M phi / colsum]
      warm-start + joint sign rule]                            │                       │
                 │                                             └───────────►───────────┘
                 ▼                                                                     ▼
   BundleResult { eci, pci, diversity, ubiquity, kept_*, proximity, density, diagnostics }
```

### What goes in

A single numeric matrix for one year: rows are countries, columns are products, entries are export values (TradeWeave feeds it BACI values in thousands of USD, but the math is unit-agnostic; RCA is a ratio of shares, so the currency unit cancels). In Python this is a two-dimensional NumPy array, the in-memory equivalent of an Excel sheet of numbers with no labels. You keep the row and column labels (ISO country codes, HS6 product codes) on your side and map them back afterwards.

There are three entry points, depending on how far along your data already is:

- `bundle_from_exports(exports, ...)`: raw export values in, everything computed for you.
- `bundle_from_rca(rca, threshold=1.0, ...)`: you already have an RCA matrix (this repo's parity tests feed TradeWeave's exact published `rca_matrix` values in here, to isolate the complexity math from RCA reconstruction).
- `bundle_from_m(m, ...)`: you already have the binary 0/1 specialization matrix.

### What it computes

The full Hidalgo-Hausmann bundle, in economist terms:

1. **RCA (Balassa, 1965).** A country's share of a product in its export basket, divided by that product's share of world trade. Countries with zero exports and products nobody exports produce zero rows/columns with no division-by-zero surprises; ordinary magnitudes (`[1e-140, 1e140]`) take a zero-overhead fast path, while extreme or wide-dynamic-range matrices (even spanning `1e308` and `1e-320` in the same matrix) decompose per-row, per-column, and global totals into exact IEEE-754 mantissa and binary-exponent pairs so totals and shares never overflow or underflow. The Python entry points validate that gross exports are 2D, real-valued, numeric (rejecting complex, temporal, string, and structured dtypes), finite, and non-negative.
2. **Binary specialization matrix M.** Entry is 1 where RCA is finite and `>= threshold` (default 1.0), else 0 (`NaN` and `±Inf` map to 0): "does this country meaningfully export this product?" `bundle_from_m` validates that `M` contains only binary `0/1` values.
3. **Diversity and ubiquity.** Row and column sums of M: how many products a country exports competitively, and how many countries export a given product.
4. **ECI and PCI (Hidalgo & Hausmann, 2009; Hausmann et al., 2014).** The second eigenvector of the country-side and product-side "reflections" matrices, standardized to mean 0 and population standard deviation 1 (`ddof=0`, matching NumPy `.std()`). The two eigenvectors are dual singular vectors of one matrix, so their signs are fixed jointly, not separately: ECI is oriented to correlate positively with diversity (the Atlas convention), and PCI then takes the sign that keeps it positively collinear with the mean ECI of each product's exporters, `D_p^-1 M^T ECI` (exactly `corr = +1` when `lambda2` is simple). Only when diversity is constant does the anchor move to PCI (negative correlation with ubiquity), with ECI following by the same duality. On real trade data both degree rules agree; on weakly nested matrices they can disagree, and orienting each side by its own rule then returns a PCI that is the exact negative of its ECI dual. Negative PCI values are preserved, never filtered.
5. **Product proximity (Hidalgo et al., 2007).** For each pair of products, the minimum of the two conditional probabilities of co-export, computed as the co-export count divided by the larger of the two products' ubiquities. Symmetric and bounded in `[0, 1]`, with 1s on the diagonal for active products (a product nobody exports gets a zero row, zero column, and zero diagonal).
6. **Density.** For each country-product pair, how close a country's current export basket sits to a product: the proximity-weighted share of that product's neighborhood the country already occupies, bounded in `[0, 1]`.

House rules encoded in the math: countries with zero diversity are dropped before the eigenvector step; if fewer than 3 diversified countries remain (and symmetrically for products), or if the matrix is rank-1 (`lambda2 == 0`, e.g. every country exports every product), complexity is undefined for that input and the library raises a `ValueError` rather than returning nonsense. Products with zero ubiquity are excluded from PCI. Ubiquity is computed over all countries before any filtering, matching the Python reference. If the country-product graph splits into disconnected components, `lambda2 = 1` and ECI only labels the components; with three or more components the second eigenvalue is repeated and the eigenvector is not unique, so check connectivity (or `eci_eigenvalue` near 1) before ranking.

### What comes out

A Python dictionary (typed as `BundleResult` in `python/hidalgo/__init__.pyi`) of NumPy arrays and solver diagnostics:

`eci`, `pci`, `diversity` (kept countries only, aligned with `eci`), `ubiquity` (all products, including zeros), `proximity` (product x product), `density` (country x product), `kept_countries` and `kept_products` (the row and column positions that survived filtering, so you can map results back to your own country and product labels), plus `eci_converged` / `pci_converged`, `eci_residual` / `pci_residual` (`||S v - mu v||`), and `eci_eigenvalue` / `pci_eigenvalue` (Rayleigh-quotient estimates of `lambda2`).

One matrix per call, one year per matrix. Looping over years is the caller's job, same as the Python scripts it replaces.

## The algorithms, honestly stated

Two formulations of complexity exist in the literature, and this repo implements the second:

- **Method of reflections** (Hidalgo and Hausmann's original iterative scheme): repeatedly average diversity and ubiquity back and forth between countries and products. `hidalgo` does *not* run this iteration.
- **Eigenvector formulation** (the Atlas / spectral method): ECI is defined directly as the second eigenvector of the country reflections matrix, and PCI as the second eigenvector of the product-side counterpart. This is what TradeWeave's Python reference computes with `np.linalg.eig`, and it is exactly what `hidalgo` computes.

The two are related but not identical. The reflections values themselves converge to a constant (every country's `k_{c,N}` tends to the same number), because the trivial eigenvector dominates; what survives after standardizing each iteration is the ordering set by the second eigenvector. Mealy, Farmer and Teytelboym (2019) make this precise and show that ECI is the spectral-clustering (Fiedler-type) partition of the country similarity graph.

An eigenvector, for this purpose, is a special weighting of countries (or products) that the reflections matrix maps onto a scaled copy of itself; the scaling factor is the eigenvalue. The *first* eigenvector of a reflections matrix is mathematically trivial (the matrix is row-stochastic, meaning each row sums to 1, so its top eigenvalue is exactly 1 with a constant eigenvector carrying no information). The *second* eigenvector is the complexity ranking.

Where `hidalgo` differs from the NumPy reference is purely in *how* it finds that second eigenvector:

- **Power iteration** instead of full decomposition. Multiply a trial vector by the matrix, rescale, repeat; the vector converges to the dominant eigenvector. This is the cheap classical workhorse, needing only matrix-times-vector products.
- **Deflation and initialization.** The first eigenvector `w1 = normalize(sqrt(d))` is known in closed form, so it is projected out via two-pass Gram-Schmidt (Kahan-Parlett re-orthogonalization) on the symmetric similar operator `S = D^-1/2 A D_other^-1 A^T D^-1/2`, leaving the second eigenvector as the dominant survivor. The starting vector is generated deterministically from SplitMix64 (avoiding high-symmetry initializations like `[1, -1, 1, -1, ...]` that can be orthogonal to the true second eigenvector on paired or block-symmetric trade graphs), and null-space collapse (`lambda2 == 0` on rank-1 matrices) is detected before the residual check with a second deterministic seed fallback.
- **SVD duality warm-start for PCI.** Because `S_c = X X^T` and `S_p = X^T X` share the exact same non-zero spectrum and singular vectors, the product-side solve is warm-started from `D_p^-1/2 M^T eci_raw` and then independently verified against `||S_p v - mu v|| < tol`. This enforces exact ECI-PCI singular subspace consistency and typically verifies PCI in 0-2 iterations.
- **No shift.** The symmetric similar operator `S = X Xᵀ` (with `X = D^-1/2 A D_other^-1/2`) is positive semi-definite, so its whole spectrum already lies in `[0, 1]` and nothing pushes an eigenvalue negative. Plain power iteration deflated against the known top eigenvector therefore already converges to the second eigenvector, at a rate set by `lambda3 / lambda2`. An earlier version of the solver shifted the iteration to `S + I` to defend against negative eigenvalues that this matrix cannot produce; the shift only slowed convergence, changing the rate to `(1 + lambda3) / (1 + lambda2)`, a ratio strictly closer to 1. Removing it was a bug fix, not a tuning choice: on TradeWeave's 2024 country matrix it cut the iteration count roughly 5x.
- **Stopping on the eigenvalue residual**, not the step between iterates. The step between successive unit vectors understates the true angular error by a factor that grows with the convergence rate, so a step-size stopping rule can declare convergence well before the eigenvector direction has actually settled; on the 2024 TradeWeave country matrix this amplification was large enough to transpose the rank of one adjacent pair of countries against NumPy's full eigendecomposition. The solver instead stops when `||S v - mu v||` (the Rayleigh-quotient residual) drops below `tol`, which by the Davis-Kahan bound controls the angular error directly. See `crates/hidalgo-core/src/eig.rs` module docs for the full argument and the worked numbers.
- **Matrix-free.** The roughly 6,000 x 6,000 product reflections matrix is never built in memory at all. Applying it to a vector is decomposed into two multiplications with the reduced active-country x active-product matrix `Mkp` plus elementwise rescalings. The PyO3 bindings release the GIL (`py.detach`) during Rust execution.

The payoff: each iteration costs two passes over the countries x products matrix (order `C x P` operations), instead of the order `P^3` cost of a dense eigendecomposition of the product-side matrix, and in practice the iteration converges in tens of rounds. Because downstream everything is z-scored and ranked, only the eigenvector's direction matters, so the result is the same ranking `np.linalg.eig` produces. That equivalence is not assumed; it is tested (next two sections). A full dense eigensolver (a hand-written Jacobi routine) also exists in the repo, but only inside test code, as an independent oracle to check the fast solver against.

**A provenance caveat, stated plainly.** TradeWeave's published `pci_rankings.parquet` is a hybrid. The HS92 core catalog, the 5,115 HS6 codes in `products.parquet` (2026-09-07), is scored by the eigenvector method, which is what `hidalgo` implements. The remaining extended products from later HS revisions (HS96 to HS22) are scored by a different formula in TradeWeave's `data/compute_ext_rankings.py` ("PCI = mean ECI of exporters with RCA >= 1") and inserted into the same table. For 2024 the published table carries 6,266 products, of which 4,762 fall in the core catalog and 1,504 are the extended add-on (2026-09-07, counted with DuckDB). `hidalgo` intentionally does not reproduce that add-on, so parity against the published file is checked on the core universe only.

## Technology choices, and what was rejected

**Why Rust instead of pure Python/NumPy.** Rust is a compiled systems language: the code is translated to machine instructions ahead of time, so tight numerical loops run at full hardware speed instead of through Python's interpreter. Honestly attributed, most of the measured gain here comes from the *algorithm* (computing one eigenvector instead of a full spectrum); a careful NumPy implementation of power iteration would also be much faster than `np.linalg.eig`. Rust then buys the rest: the proximity and density kernels are exactly the cache-friendly, embarrassingly parallel loops (memory is read in the order the CPU handles best, and each output piece can be computed independently, so extra CPU cores help almost linearly) where compiled code with explicit threading wins, and the whole bundle comes back in a quarter of a second with deterministic results across thread counts (the parallel kernels sum each output entry in a fixed order, so the same input gives bit-identical output no matter how many CPU cores run it, which matters for reproducible research).

**Why not C++ or Cython.** Both could hit similar speeds. C++ offers no memory safety net (the class of crash-and-corruption bugs Rust's compiler rules out) and a messier build story for shipping into Python. Cython lives halfway between Python and C, which means maintaining a hybrid dialect and a build chain of its own. Rust plus its packaging tools gives one clean, self-contained artifact. (This paragraph is design rationale; the repo's own documents record the Rust decision and the dependency decisions, not a formal bake-off against C++/Cython.)

**Why no BLAS/LAPACK or heavy linear-algebra dependency.** A documented decision in the implementation plan: the original design sketch considered the `faer` linear-algebra crate, and the plan explicitly dropped it. The core crate's only runtime dependency is `rayon` (a Rust library for spreading loops across CPU cores). The only dense matrix product needed is a single M-transpose-times-M, easily hand-written, and avoiding external math libraries means the crate builds anywhere a Rust compiler exists, with nothing to link against.

**Why PyO3 and maturin.** PyO3 is the bridge that lets Python call Rust functions as if they were ordinary Python functions; maturin is the build tool that compiles the Rust and installs the result into a Python environment in one command. Together they mean the economist-facing surface is entirely Python: `import hidalgo`, pass NumPy arrays, get NumPy arrays back. Nobody using the library ever reads or writes Rust. The alternative of shipping a Rust command-line program with CSV files in and out was rejected as a workflow (the design spec lists "no CLI binary" as an explicit non-goal): the data lives in Python, so the library goes to the data.

## Performance: the measured numbers

**Method.** `tests/bench_compare.py` loads TradeWeave's latest `rca_matrix` year into a dense NumPy array, then times two paths on that same matrix: a NumPy reference doing two `np.linalg.eig` calls (ECI and PCI) plus proximity, and `hidalgo.bundle_from_rca`. Each path is timed once per run with `time.perf_counter`. There is no warm-up round, no repetition inside a run, and no statistical treatment: the script reports one wall-clock time per path.

**Machine.** MacBook Air, Apple M5, 10 cores, macOS 26.6.2, hidalgo built with `maturin develop --release`, NumPy 2.4.6, Python 3.11.15.

**Input.** Year 2024, 226 countries by 6,266 products.

**Code measured (2026-09-07).** The unshifted residual-stopping solver from `fix/eci-numpy-parity` (PR #2, since merged into `main`).

**Result, three consecutive runs on 2026-09-07:**

| Run | NumPy reference | hidalgo | Ratio |
|---|---|---|---|
| 1 | 44,873.6 ms | 294.6 ms | 152.3x |
| 2 | 51,507.2 ms | 421.6 ms | 122.2x |
| 3 | 51,645.7 ms | 377.9 ms | 136.7x |

The honest summary is a range, 122x to 152x, not a single figure. The three runs also disagree on the NumPy side by more than machine noise alone would explain, so absolute run-to-run comparison against the pre-fix numbers below is not exact; the spread within these three runs is machine load, not algorithmic variance, and it is the reason this document does not quote one decimal-place number. The comparison also mildly favors NumPy: hidalgo's time includes density, which the NumPy path never computes.

**On earlier published figures.** An earlier version of this README recorded 126.9x from a run on 2026-08-11 (30,732 ms against 242 ms, 226 countries by 6,429 products); that exact ratio did not reproduce and the product count has since changed to 6,266, so it was replaced with a directly re-measured range. That replacement, 82x to 115x, was itself measured against the solver's earlier, shifted convergence code, before the fix described above. Removing the spectral shift cut hidalgo's iteration count roughly 5x on TradeWeave's 2024 country matrix, which lowered hidalgo's wall-clock time and moved the measured ratio to the 122x-152x above. Treat any single ratio from this benchmark as an order-of-magnitude statement, not a fixed number: it moves with hardware, machine load, and the solver's own convergence behavior.

The gain comes from skipping `np.linalg.eig`, which computes the full spectrum of the roughly 6,000 x 6,000 product reflections matrix just to extract one eigenvector, where hidalgo's matrix-free deflated power iteration needs only matrix-vector products and converges in tens of iterations. The two-orders-of-magnitude scale of the gap holds across all three runs; the precise multiple does not.

To reproduce: `python tests/bench_compare.py` from the project environment, with the TradeWeave parquet tree available (set the environment variable `HIDALGO_TRADEWEAVE_DATA` if it is not at `~/tradeweave/data/parquet`). Your hardware, your NumPy build, and your machine load will all move the number.

## Correctness: how we know the math is right

Speed without verified correctness would be worthless for research. The test suite (`pytest tests/`) gates every change with three layers:

1. **Algorithm proof, provenance-independent.** On the same input matrix, hidalgo must agree with NumPy's full `np.linalg.eig` / `np.linalg.eigh`. On TradeWeave's 2024 parquet ([`tests/test_parity.py`](tests/test_parity.py)) the assertion threshold is Spearman rank correlation > 0.9999999 for both ECI and PCI. Independently of external data, [`tests/test_invariants.py`](tests/test_invariants.py) checks dense `np.linalg.eigh` parity (z-scores to `1e-9`, `lambda2` to `1e-12`), Balassa weighted-average conservation identities, extreme-scale and wide-dynamic-range RCA invariance, transpose duality, high-multiplicity biregular and nearly-rank-1 topologies, permutation invariance, zero-row/zero-column embedding, non-contiguous/negative-stride/read-only/broadcast memory layouts, independent residual verification, proximity/density bounds, and `ValueError`/`TypeError` validation guards.
2. **Deployed parity.** hidalgo must reproduce TradeWeave's published `eci_rankings` / `pci_rankings` ordering on the HS92 core catalog (Spearman > 0.99999), and its proximity must match the published `product_proximity` values to better than 1e-3. This is the layer that shows it can drop into the live pipeline without changing published results. (Core universe only, for the hybrid-PCI reason explained above.)
3. **Rust-side unit tests.** 41 tests in `hidalgo-core` covering empty-dimension `Matrix`, Balassa RCA scale invariance (including `1e308`, `1e-320`, and 608-order dynamic ranges via exact binary-exponent normalization) and accounting identities, `NaN`/`Inf`/negative sanitization, paired/block-symmetric and disconnected bipartite graphs, biregular high-multiplicity and nearly-rank-1 matrices, rank-1 null-space non-convergence, scale-invariant warm-start deflation, constant-vector and overflowing-mean/opposite-sign `zscore`/`corr` guards, transpose duality, ECI-PCI SVD duality and joint sign orientation (including a 400-matrix pseudo-random property test), uniform-ubiquity and uniform-diversity sign tie-breaking, proximity symmetry/bounds/non-finite/negative-ubiquity guards, density monotonicity, and cyclic-Jacobi oracle parity.

**TradeWeave parquet parity (re-measured 2026-12-25 on the agentbox2 parquet tree, year 2024, 5 checks passed, 0 failed):**

| Check | Measured | Threshold | Result |
|---|---|---|---|
| Algorithm: ECI vs `np.linalg.eig`, n=226 | Spearman 1.000000000000, residual 8.58e-13 | > 0.9999999 | passes |
| Algorithm: PCI vs `np.linalg.eig`, n=4,762 | Spearman 0.999999993749, residual 7.54e-13 | > 0.9999999 | passes |
| Deployed: ECI vs published, n=226 | Spearman 1.00000000 | > 0.99999 | passes |
| Deployed: PCI vs published, n=4,762 | Spearman 0.99999999 | > 0.99999 | passes |
| Deployed: proximity, 3,005,162 pairs | max abs diff 5.00e-05 | < 1e-3 | passes |

The 2026-09-07 run on the laptop's parquet tree recorded PCI Spearman 1.000000000000; the 2026-12-25 figure is identical with and without the sign-orientation fix below, so the difference comes from the input tree, not the solver.

**Historical bug note.** Prior to PR #2 (`fix/eci-numpy-parity`, merged into `main`), `test_algorithm_matches_numpy_eig` failed at ECI Spearman 0.9999989604 because the solver shifted to `(S + I)` and stopped on iterate step size rather than eigenvalue residual. Both were fixed in PR #2. A subsequent adversarial review (2026-12-24) caught and fixed four additional numerical/API edge cases: (a) `[1, -1, 1, -1, ...]` initialization collapsing to wrong eigenspaces on paired/block-symmetric graphs (fixed with SplitMix64 init + Kahan-Parlett two-pass deflation), (b) unreachable `lambda2 == 0` guard causing rank-1 matrices to claim `converged=True` on arbitrary seed values, (c) single `NaN`/negative export poisoning and `+Inf` RCA binarizing to 1, and (d) empty-column `matvec` panic plus missing binary validation on `bundle_from_m`. A cross-model review on 2026-12-25 found that ECI and PCI were oriented independently (ECI by diversity, PCI by ubiquity): on 1,157 of 2,936 converged random 0/1 matrices (4-8 rows and columns), the returned PCI was exactly anti-collinear with the mean ECI of its exporters. Signs are now fixed jointly through the ECI-PCI duality; TradeWeave 2024 parity is unchanged. A third hardening pass (2026-12-25) replaced global `2^±512` RCA scaling with exact IEEE-754 per-row/per-column/global binary-exponent normalization (eliminating underflow on 600-order mixed-scale inputs like `1e308` alongside `1e-320`), added explicit constant-vector and overflowing-mean/opposite-sign guards in `zscore()`/`corr()`, guarded negative ubiquity in `proximity()`, added scale-invariant warm-start normalization before `w1` deflation in `eig.rs`, moved PyO3 outputs to zero-clone array handoff (eliminating a ~325 MB duplicate copy at 6,266 products), shipped PEP 561 `py.typed` stub discovery, and tightened Python API validation for non-2D, complex, temporal, string, structured, and boolean `max_iters`/`threshold`/`tol` inputs.

The parity tests in [`tests/test_parity.py`](tests/test_parity.py) require the TradeWeave parquet data (and optional `duckdb`, `pandas`, `scipy`) locally and skip cleanly when absent. The full local verification gate (`bash scripts/verify.sh`) runs hygiene checks, `cargo test --workspace` (41 passed), `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings), `ruff check` (from `.venv` or `PATH`), and `pytest tests/` (20 data-independent tests passed; 3 TradeWeave parquet tests run when data is present).

## Installing and using it

Prerequisites, one-time (commands from the repo's implementation plan):

```bash
# the Rust compiler toolchain
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
# maturin, the Rust-to-Python build tool, installed via uv
uv tool install maturin
```

Build and install into a project environment (run inside the `hidalgo` folder):

```bash
uv venv && source .venv/bin/activate
uv pip install numpy
maturin develop --release
```

`uv venv` creates a virtual environment (a private, disposable Python installation for this project, so nothing touches your system Python). `maturin develop --release` compiles the Rust with full optimizations and installs the result into that environment. Requires Python 3.9 or newer.

Then, from Python:

```python
import numpy as np
import hidalgo

# Rows = countries, columns = products (unit-agnostic gross exports)
exports = np.array([
    [100.0, 80.0, 60.0, 10.0,   0.0],
    [ 90.0, 70.0,  5.0,  0.0,   0.0],
    [ 50.0,  5.0,  5.0, 90.0,  80.0],
    [  0.0,  0.0, 10.0, 80.0, 100.0],
    [ 10.0, 60.0, 70.0,  0.0,   5.0],
])
rca_matrix = hidalgo.rca(exports)
out = hidalgo.bundle_from_rca(rca_matrix, threshold=1.0)
out["eci"], out["pci"], out["proximity"], out["density"]
out["kept_countries"], out["kept_products"]  # indices mapping back to your rows/cols
```

`bundle_from_exports(exports, ...)` computes RCA for you first; `bundle_from_m(m, ...)` takes a pre-binarized `0/1` matrix; `rca(exports)` returns just the RCA matrix. The package exports exactly these four names ([`python/hidalgo/__init__.py`](python/hidalgo/__init__.py)) and ships PEP 561 type stubs ([`python/hidalgo/__init__.pyi`](python/hidalgo/__init__.pyi)). Inputs may be any 2D real-valued array-like (float, integer, or boolean arrays, nested lists); they are converted to `float64` before the Rust call, without a copy when already `float64`, while non-2D, complex, or non-numeric inputs raise an explicit `ValueError`. Every bundle function accepts `max_iters` (default 100000, non-negative integer) and `tol` (default 1e-12, must be finite and positive) for the eigenvector iteration; `bundle_from_exports` and `bundle_from_rca` also accept `threshold` (default 1.0, must be finite), while `bundle_from_m` does not, because its input is already binary. All three raise a `ValueError` ("complexity undefined for input") when fewer than 3 diversified countries or 3 exported products remain, when the matrix is rank-1 (`lambda2 == 0`), or when the eigenvector is constant (zero variance), and raise `ValueError`/`TypeError` on invalid inputs (negative/non-finite exports, non-binary `M`, negative/non-integer `max_iters`, non-positive/non-finite `tol`, or non-finite `threshold`).

To run the full local verification gate (hygiene, `cargo test`, `cargo clippy -D warnings`, and `pytest`) or benchmark:

```bash
uv pip install pytest                  # runs all 20 data-independent tests
bash scripts/verify.sh

# Optional: TradeWeave parquet parity tests and benchmark (requires local parquet tree)
uv pip install scipy pandas duckdb
python tests/bench_compare.py          # see Performance
```

## Repository map

```
hidalgo/
  Cargo.toml                    # Rust workspace manifest (lists the two crates)
  LICENSE                       # MIT License
  rust-toolchain.toml           # pins the stable Rust compiler channel
  pyproject.toml                # Python packaging: maturin build backend, deps
  scripts/
    verify.sh                   # executable local-CI gate (hygiene, cargo test/clippy, pytest)
  crates/
    hidalgo-core/               # the math, pure Rust, no Python anywhere
      src/matrix.rs             #   dense matrix type + parallel matrix-vector kernels
      src/rca.rs                #   Balassa RCA and finite-threshold binarization to M
      src/eig.rs                #   matrix-free deflated power iteration (SplitMix64 init, residual stop)
      src/complexity.rs         #   ECI/PCI: SVD warm-start -> z-score -> Atlas sign rules
      src/proximity.rs          #   product proximity and density
      src/testutil.rs           #   test-only Jacobi eigensolver (the oracle)
      src/lib.rs                #   bundle entry points tying the pipeline together
    hidalgo-py/                 # the Python bridge (PyO3), builds to hidalgo._hidalgo
      src/lib.rs                #   validated NumPy arrays in, GIL-released compute, dict out
  python/hidalgo/               # the Python package a user imports
    __init__.py                 #   friendly names + 2D/real/max_iters guards (float64 coercion)
    __init__.pyi                #   type stubs (BundleResult TypedDict + signatures)
    py.typed                    #   PEP 561 marker enabling downstream mypy/pyright checks
  tests/
    test_smoke.py               # quick no-data sanity checks
    test_invariants.py          # data-independent NumPy parity & mathematical invariant suite
    test_parity.py              # TradeWeave parquet parity gate vs NumPy and published rankings
    bench_compare.py            # the wall-clock benchmark script
    conftest.py                 # locates the TradeWeave parquet tree, skips if absent
  docs/superpowers/
    specs/2026-06-02-hidalgo-design.md   # design spec (math reference, decisions)
    plans/2026-06-02-hidalgo.md          # step-by-step implementation plan
```

## Status and roadmap

Status, verified on `main` (2026-12-25):

- Version 0.1.0 in all three manifests (`crates/hidalgo-core/Cargo.toml`, `crates/hidalgo-py/Cargo.toml`, `pyproject.toml`), licensed under MIT (`LICENSE`).
- All eight Rust source files exist, `cargo clippy --workspace --all-targets -- -D warnings` passes cleanly, `cargo test --workspace` passes (41 tests), `ruff check python/ tests/` passes (0 errors), and `pytest tests/` passes all 20 data-independent tests (3 parquet-gated parity tests skip cleanly when TradeWeave parquet is absent).
- The unshifted residual-stopping solver (`fix/eci-numpy-parity`, PR #2) and PyO3/numpy 0.29 upgrade (PR #3) are merged on `main`, along with the 2026-12-24/25 numerical and API hardening (SplitMix64 init, Kahan-Parlett deflation, rank-1 null-space detection, SVD PCI warm-start, joint ECI/PCI sign duality, extreme-scale RCA stability, zero-clone PyO3 handoff, PEP 561 typing, and strict input validation).
- Distribution is local-only by design: v1 explicitly does not publish to PyPI or crates.io. Consumers install with `maturin develop` or a locally built wheel.
- The core crate has one runtime dependency (`rayon` 1.10) and one dev-dependency (`approx` 0.5). Python requires 3.9 or newer and NumPy 1.24 or newer (`pyproject.toml`).

Declared v1 non-goals (from the design spec): no command-line binary, no internal multi-year loop, no streaming or incremental updates, no GPU, no hand-rolled SIMD, no services/green/EBOPS-specific variants (callers pass whatever country x product matrix they like).

Roadmap, per the implementation plan's final task: wire `hidalgo` into TradeWeave's ingestion scripts (swap the `np.linalg.eig` block for `hidalgo.bundle_from_m`, keep the parquet outputs identical), gated on the parity tests staying green, and later reuse from BDPolicyLab. That wiring happens in the TradeWeave repository, not here; whether it has landed is not tracked in this repo.

## Glossary

- **BACI**: CEPII's cleaned, reconciled version of world bilateral trade data at the HS6 product level; TradeWeave's underlying trade dataset.
- **Binding (Python binding)**: a bridge layer that lets Python call functions written in another language as if they were native Python functions.
- **Cargo**: Rust's build tool and package manager, the counterpart of Python's pip/uv.
- **Crate**: Rust's word for a code library or package. This repo contains two: the math core and the Python bridge.
- **Deflation**: removing a known eigenvector from a trial vector during iteration so the method converges to the next eigenvector instead. How this solver reaches the second eigenvector.
- **Density**: for a country and a product, the proximity-weighted share of that product's neighborhood already present in the country's export basket; a measure of how "nearby" a currently unexported product is.
- **Diversity**: the number of products a country exports with RCA at or above the threshold (a row sum of M).
- **DuckDB**: an in-process analytical database used by the tests to read parquet files with SQL; no server needed.
- **ECI (Economic Complexity Index)**: a country ranking derived from the second eigenvector of the country reflections matrix; standardized to mean 0, standard deviation 1.
- **Eigenvector (and eigenvalue)**: a vector that a matrix maps onto a scaled copy of itself; the scale factor is the eigenvalue. Complexity indices are defined as particular eigenvectors of the reflections matrices.
- **HS6 / HS92**: the Harmonized System, the international product classification for trade; HS6 is its six-digit (finest widely comparable) level, and HS92, HS96, ..., HS22 are its successive revisions.
- **Matrix-free**: an algorithm that never builds the big matrix it analyzes, only applies it to vectors through cheaper intermediate operations. Saves both memory and time here.
- **Maturin**: the build tool that compiles the Rust code and installs it into a Python environment as an importable module, in one command.
- **Method of reflections**: Hidalgo and Hausmann's original iterative averaging of diversity and ubiquity; its raw values converge to a constant, and its standardized ordering approaches the second-eigenvector ranking that this repo computes directly.
- **NumPy**: Python's standard array and linear-algebra library; the format in which all data enters and leaves `hidalgo`.
- **Parity test**: a test asserting that a new implementation reproduces a reference implementation's results on the same input; this repo's correctness gate.
- **Parquet**: a compressed columnar file format for tabular data; how TradeWeave stores its computed metrics.
- **PCI (Product Complexity Index)**: a product ranking derived from the second eigenvector of the product reflections matrix; routinely negative for simple products, and negatives are never filtered.
- **Power iteration**: repeatedly multiplying a trial vector by a matrix and rescaling, which converges to the dominant eigenvector; the classical cheap eigenvector method.
- **Proximity**: the Hidalgo et al. (2007) product-space measure: for two products, the minimum of the two conditional probabilities of co-export, computed as co-export count over the larger ubiquity.
- **PyO3**: the Rust library implementing the Python binding layer; what makes `import hidalgo` work.
- **pytest**: Python's standard test runner; `pytest tests/` executes the correctness suite.
- **rayon**: a Rust library that parallelizes loops across CPU cores; the math core's only runtime dependency.
- **RCA (revealed comparative advantage, Balassa index)**: a country's export share in a product divided by the world export share of that product; values at or above 1 mark meaningful specialization.
- **Reflections matrix**: the country-by-country (or product-by-product) matrix built from M and the diversity/ubiquity counts whose second eigenvector defines ECI (or PCI).
- **Rust**: a compiled systems programming language combining C/C++-class speed with compile-time memory safety; the language of the math core.
- **Spearman rank correlation**: correlation between the *ranks* of two variables; equals 1.0 when two methods order every observation identically, the metric used by the parity tests.
- **Ubiquity**: the number of countries exporting a product with RCA at or above the threshold (a column sum of M).
- **uv**: a fast Python package and environment manager; used here instead of pip.
- **Virtual environment**: a private, project-local Python installation, so a project's packages never interfere with the system or with other projects.
- **Wheel**: Python's binary package format; `maturin build --release` produces one so the compiled library can be installed elsewhere without recompiling.
- **z-score**: standardizing a variable by subtracting its mean and dividing by its standard deviation; both ECI and PCI are reported as z-scores.

## Citation

If you use `hidalgo` in research, cite the software alongside Hidalgo & Hausmann (2009) and Hausmann et al. (2014):

```bibtex
@software{hossen_hidalgo_2026,
  author  = {Hossen, Md Deluair},
  title   = {hidalgo: Fast Rust Economic-Complexity Kernels (ECI, PCI, Proximity, Density)},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/deluair/hidalgo},
  license = {MIT}
}
```

## References

- Balassa, B. (1965). Trade Liberalisation and "Revealed" Comparative Advantage. *The Manchester School*, 33(2), 99–123.
- Hidalgo, C. A., Klinger, B., Barabási, A.-L., & Hausmann, R. (2007). The Product Space Conditions the Development of Nations. *Science*, 317(5837), 482–487.
- Hidalgo, C. A., & Hausmann, R. (2009). The building blocks of economic complexity. *PNAS*, 106(26), 10570–10575.
- Mealy, P., Farmer, J. D., & Teytelboym, A. (2019). Interpreting economic complexity. *Science Advances*, 5(1), eaau1705.
- Hausmann, R., Hidalgo, C. A., Bustos, S., Coscia, M., Simoes, A., & Yildirim, M. A. (2014). *The Atlas of Economic Complexity: Mapping Paths to Prosperity*. MIT Press.

## Author and license

Written and maintained by Md Deluair Hossen, PhD, an international trade economist, as the computational kernel behind the TradeWeave trade-analytics platform.

MIT License; see [`LICENSE`](LICENSE).
