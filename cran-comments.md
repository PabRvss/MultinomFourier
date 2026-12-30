## Release summary
This is an update of MultinomFourier to version 1.2.0.

Key updates in this version:
* Added an upper bound on the Poissonized aliasing error (`c_Q` via Chernoff bound and `alpha_bar_Q = (D_Q + c_Q) / (1 - c_Q)`), updating the doubling rule for `Q` to stop on `alpha_bar_Q <= 1e-10` (or the rounding floor of `D_Q`).
* Handled observations attaining the minimum of the statistic (`at_minimum = TRUE`), where no finite `gamma*` exists, returning the exact boundary atom `P(T = T(x))` with `n_terms = 0`.
* Added `gamma_at_bound` to flag when the saddlepoint search terminates at an endpoint of its bracket.
* Avoided up-front `NaN` initialization of the deep extrapolation history (`deep_arr`), so `max_terms` no longer inflates runtime when convergence happens earlier.
* Fixed `pval_exact()` for `K = 1` so the single composition is counted once.

## Test environments
* local: Windows 11 x86_64, R 4.5.1, Rtools45
* local: macOS aarch64 (Apple Silicon M4), R 4.4.2, Apple Clang
* R-hub v2 (GitHub Actions):
  - linux (R-devel, Ubuntu container)
  - clang-asan (Linux R-devel, AddressSanitizer)
  - macos-arm64 (macOS R-devel, ARM64)
  - windows (Windows Server, R-devel)

## R CMD check results

0 errors | 0 warnings | 0 notes
