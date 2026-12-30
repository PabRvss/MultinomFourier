# MultinomFourier 1.2.0

## New features

* **Upper bound on the aliasing:** the Poissonized Fourier method now returns `c_Q` (Chernoff bound on the total-count tails beyond `2Q`) and `alpha_bar_Q = (D_Q + c_Q)/(1 - c_Q)`, an upper bound on the relative aliasing `alpha(Q)` that is valid for every statistic (in exact arithmetic), next to the lower bound `D_Q`. The doubling of `Q` now stops when `alpha_bar_Q` is below `1e-10` (or `D_Q` reaches its rounding floor), instead of when `D_Q` is. If the cap on `Q` is hit first, the reported values are those of `Q/2`.

* **Atom at the minimum of the statistic:** when the observation attains the minimum of the statistic there is no finite `gamma*`; `pval_fourier()` now returns the exact atom `P(T = T(x))` (summing the tied vertices), with `n_terms = 0`, and sets `at_minimum = TRUE`.

* **`gamma_at_bound`:** `TRUE` when the search for `gamma` stopped at an end of its bracket.

## Bug fixes

* **`max_terms` no longer affects the run time:** the history of the deep extrapolation table was filled with `NaN` over `max_terms` entries up front; it is now initialized as the series advances.

* **Exact with `K = 1`:** the single composition is counted once (before, the check was `r <= 0` for any count).

# MultinomFourier 1.1.0

## New features

* **Log-scale assembly for extreme p-values:** Fourier series terms are now computed relative to a common magnitude scale, and p-values are assembled using signed log-sum-exp. This avoids underflow during series accumulation and preserves finite, accurate `log_pval` values even when the corresponding `pval` is smaller than the minimum representable positive `double` (\(\approx 5 \times 10^{-324}\)).

* **Default extrapolation method:** Changed the default value of `extrapolate` to `3` (deep median extrapolation).

## Bug fixes

* **Underflow in the deep tail of exhaustive methods:** Fixed numerical inaccuracies in `pval_exact()` when computing extremely small p-values. The exhaustive bounds method now handles small binomial tail probabilities in log scale, avoiding underflow in the tail tables. Additionally, the log-probability shift is now adapted to the probability of the observed configuration through `exhaustive_log_shift()`, ensuring that the accumulated probability mass remains within the representable numerical range. This fixes previously underestimated p-values and incorrect `-Inf` results in the deep tail. For p-values above approximately \(10^{-304}\), the shift remains zero and the previous calculation is preserved.

* **Numerical stability checks in exhaustive methods:** Added a defensive check (`status = 4`) when the accumulated probability mass is non-finite or falls below the expected numerical threshold. In such cases, `pval_exact()` now returns `NA` for the p-value and its logarithm, with `converged = FALSE`, rather than reporting an unreliable result.

* **First-term underflow detection:** Added a defensive status code (`status = 5`) when the first term of the Fourier series underflows and no p-value can be computed.

* **Correction for tied observation multiplicity at \(S_0\):** The boundary atom at \(S_0\) now accounts for the multiplicity of permutations of the observed configuration with equal null probabilities (`log_ties`), correcting the underestimation of `log_pval` at symmetric boundary vertices.
