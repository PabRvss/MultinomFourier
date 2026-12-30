# Aliasing bounds (c_Q, alpha_bar_Q), the atom when x attains the minimum of the statistic,
# gamma_at_bound, and Exact with K = 1.

test_that("alpha_bar_Q brackets the aliasing and meets the tolerance", {
  x <- c(14, 12, 10, 8, 6); p <- (1:5) / 15
  for (st in c("llr", "pmf")) {
    fit <- pval_fourier(x, p, stat = st, n_threads = 1)
    expect_equal(fit$status, 0L)
    expect_true(is.finite(fit$alpha_bar_Q))
    expect_gte(fit$alpha_bar_Q, fit$D_Q)
    expect_gte(fit$c_Q, 0)
    expect_lt(fit$c_Q, 1)
    expect_false(fit$at_minimum)
  }
})

test_that("an observation at the minimum of the statistic returns the atom", {
  # x = (N, 0, ..., 0) with p_1 smallest: the unique minimizer of the p-value statistic is
  # the vertex itself, so p = P(Y = x).
  pk <- (1:5) / 15
  for (st in c("llr", "pmf", "chi2")) {
    fit <- suppressWarnings(pval_fourier(c(50, 0, 0, 0, 0), pk, stat = st, n_threads = 1))
    expect_true(fit$at_minimum)
    expect_equal(fit$status, 0L)
    expect_equal(fit$n_terms, 0L)
    expect_equal(fit$log_pval, 50 * log(1 / 15), tolerance = 1e-10)
  }
  # Uniform probabilities: the K vertices are tied, the atom is K times the probability of one.
  fit <- pval_fourier(c(100, 0, 0, 0, 0), rep(0.2, 5), stat = "llr", n_threads = 1)
  expect_true(fit$at_minimum)
  expect_equal(fit$log_pval, log(5) + 100 * log(0.2), tolerance = 1e-10)
  # Constant statistic (every outcome ties): p = 1.
  fit <- pval_fourier(c(1, 0, 0), rep(1 / 3, 3), stat = "pmf", n_threads = 1)
  expect_true(fit$at_minimum)
  expect_equal(fit$log_pval, 0, tolerance = 1e-12)
})

test_that("the result does not depend on max_terms", {
  x <- c(14, 12, 10, 8, 6); p <- (1:5) / 15
  a <- pval_fourier(x, p, stat = "llr", n_threads = 1, max_terms = 1e5)
  b <- pval_fourier(x, p, stat = "llr", n_threads = 1, max_terms = 1e7)
  expect_equal(a$log_pval, b$log_pval, tolerance = 1e-14)
  expect_equal(a$n_terms, b$n_terms)
})

test_that("Exact with K = 1 counts the single composition once", {
  fit <- pval_exact(c(7), c(1), stat = "llr")
  expect_equal(fit$log_pval, 0, tolerance = 1e-12)
})
