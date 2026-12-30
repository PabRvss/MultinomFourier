# Helper interno para construir el objeto S3 multinomfourier
build_multfourier_s3 <- function(raw, x, p, elapsed, requested_method, stat_label, exact_terms = NULL) {
  method_name <- if (requested_method == "flexible") {
    if (!is.null(raw$method) && raw$method == 1L) "fourier" else "exact"
  } else {
    requested_method
  }
  
  gamma_val <- if (method_name == "fourier") as.numeric(raw$gamma) else NA_real_
  time_gamma_val <- if (method_name == "fourier") as.numeric(raw$eval_time) else NA_real_
  w_val <- if (method_name == "fourier") as.numeric(raw$W) else NA_real_
  n_terms_val <- if (method_name == "fourier") as.integer(raw$terms) else NA_integer_
  q_val <- if (method_name == "fourier" && !is.null(raw$Q) && !is.na(raw$Q) && raw$Q > 0) as.integer(raw$Q) else NA_integer_
  dq_val <- if (method_name == "fourier" && !is.null(raw$D_Q)) as.numeric(raw$D_Q) else NA_real_
  cq_val <- if (method_name == "fourier" && !is.null(raw$c_Q)) as.numeric(raw$c_Q) else NA_real_
  abar_val <- if (method_name == "fourier" && !is.null(raw$alpha_bar_Q)) as.numeric(raw$alpha_bar_Q) else NA_real_
  at_min_val <- method_name == "fourier" && isTRUE(raw$at_minimum == 1L)
  gab_val <- method_name == "fourier" && isTRUE(raw$gamma_at_bound == 1L)
  poissonized_val <- if (method_name == "fourier") !isTRUE(exact_terms) else NA
  
  # Status ID y mensajes sin punto al final:
  # 0: Converged
  # 1: Maximum time reached
  # 2: Maximum number of terms reached
  # 3: Could not solve the optimization of gamma
  # 4: Numerical instability detected (series magnitude explosion, or Exact mass out of range)
  # 5: First term of the series underflowed
  status_id <- as.integer(raw$status)
  status_msg <- switch(
    as.character(status_id),
    "0" = "Converged",
    "1" = "Maximum time reached",
    "2" = "Maximum number of terms reached",
    "3" = "Could not solve the optimization of gamma",
    "4" = "Numerical instability detected",
    "5" = "First term of the series underflowed; no p-value",
    "Unknown status"
  )
  
  # Si C reporto status 0 pero termino sin converger en modo fourier:
  if (method_name == "fourier" && status_id == 0L && !isTRUE(raw$converged == 1L)) {
    status_id <- 2L
    status_msg <- "Maximum number of terms reached"
  }
  
  pval_val <- as.numeric(raw$pval)
  log_pval_val <- as.numeric(raw$log_pval)
  stat_value_val <- if (!is.null(raw$stat_value)) as.numeric(raw$stat_value) else NA_real_

  # Check if p-value is smaller than 5e-324 (or underflow)
  if (!is.na(log_pval_val) && is.finite(log_pval_val)) {
    if (is.na(pval_val) || pval_val < 5e-324) {
      pval_val <- NA_real_
      if (status_id == 0L) {
        warning("The p-value is too small to represent as a positive double.\n$pval was set to NA; use $log_pval.", call. = FALSE)
      }
    }
  }

  out <- list(
    x = as.numeric(x),
    p = as.numeric(p),
    stat_value = stat_value_val,
    pval = pval_val,
    log_pval = log_pval_val,
    Poissonized = poissonized_val,
    stat = as.character(stat_label),
    method = as.character(method_name),
    status = as.integer(status_id),
    message = as.character(status_msg),
    time = if (!is.null(raw$total_time) && raw$total_time > 0) as.numeric(raw$total_time) else as.numeric(elapsed),
    gamma = gamma_val,
    time_gamma = time_gamma_val,
    W = w_val,
    n_terms = n_terms_val,
    Q = q_val,
    D_Q = dq_val,
    c_Q = cq_val,
    alpha_bar_Q = abar_val,
    at_minimum = at_min_val,
    gamma_at_bound = gab_val,
    err_rel_ext = diag_val(raw$err_rel_ext),
    err_rel_est = diag_val(raw$err_rel_est),
    n_eff = diag_val(raw$n_eff),
    nu_max_ratio = diag_val(raw$nu_max_ratio)
  )

  class(out) <- "multinomfourier"
  out
}
build_multinomfourier_s3 <- build_multfourier_s3

# Diagnosticos de la serie de Fourier: NA para el metodo exacto o si faltan
diag_val <- function(v) if (is.null(v)) NA_real_ else as.numeric(v)

# Nombres antiguos de componentes, aceptados con aviso (usar los nuevos)
multfourier_old_names <- c(Gamma = "gamma", Time_gamma = "time_gamma")

# Argumentos eliminados en esta version: se descartan con un aviso en vez de
# pasar en silencio al motor C (que los ignoraria)
removed_args <- c(
  engine = "'engine' has been removed and is ignored: the former \"speedup\" engine is always used (for Fourier terms by polynomial convolution, see 'exact_terms').",
  speedup = "'speedup' has been removed and is ignored; see 'exact_terms'.",
  precision = "'precision' has been removed and is ignored: terms are evaluated in double precision.",
  avg_window = "'avg_window' has been removed and is ignored: the reported value is the extrapolated one.",
  avg_flat = "'avg_flat' has been removed and is ignored."
)

drop_removed_args <- function(dots) {
  nm <- names(dots)
  if (is.null(nm)) return(dots)
  hit <- nm %in% names(removed_args)
  for (a in unique(nm[hit])) warning(removed_args[[a]], call. = FALSE)
  dots[!hit]
}

#' @export
`$.multinomfourier` <- function(x, name) {
  if (name %in% c("log(pval)", "log.pval", "log(p-value)", "log.p-value", "log.p_value")) {
    name <- "log_pval"
  }
  if (tolower(name) == "poissonized") {
    name <- "Poissonized"
  }
  if (name == "S0") {
    name <- "stat_value"
  }
  if (name %in% names(multfourier_old_names)) {
    new <- multfourier_old_names[[name]]
    warning(sprintf("'%s' is deprecated; use '%s' instead.", name, new), call. = FALSE)
    name <- new
  }
  .subset2(x, name)
}

#' @export
`$.multfourier` <- `$.multinomfourier`

#' @export
`[[.multinomfourier` <- function(x, i, ...) {
  if (is.character(i) && length(i) == 1L) {
    if (i %in% c("log(pval)", "log.pval", "log(p-value)", "log.p-value", "log.p_value")) {
      i <- "log_pval"
    }
    if (tolower(i) == "poissonized") {
      i <- "Poissonized"
    }
    if (i == "S0") {
      i <- "stat_value"
    }
    if (i %in% names(multfourier_old_names)) {
      new <- multfourier_old_names[[i]]
      warning(sprintf("'%s' is deprecated; use '%s' instead.", i, new), call. = FALSE)
      i <- new
    }
  }
  NextMethod()
}

#' @export
`[[.multfourier` <- `[[.multinomfourier`

# Helper interno para validar x y p (y reescalar p si rescale_p = TRUE, como
# chisq.test(): mismo valor por defecto y misma tolerancia)
validate_x_p <- function(x, p, rescale_p = FALSE) {
  if (!is.numeric(x) || length(x) < 1L) stop("'x' must be a numeric vector of counts.")
  if (!is.numeric(p)) stop("'p' must be a numeric vector of probabilities.")
  if (length(x) != length(p)) stop("'x' and 'p' must have the same length.")
  if (anyNA(x) || any(!is.finite(x))) stop("'x' must not contain NA, NaN or infinite values.")
  if (any(x < 0)) stop("'x' must contain non-negative counts.")
  if (any(abs(x - round(x)) > 1e-8)) stop("'x' must contain integer counts.")
  if (anyNA(p) || any(!is.finite(p))) stop("'p' must not contain NA, NaN or infinite values.")
  if (any(p <= 0)) stop("'p' must contain strictly positive probabilities.")
  if (!is.logical(rescale_p) || length(rescale_p) != 1L || is.na(rescale_p)) {
    stop("'rescale_p' must be TRUE or FALSE.")
  }
  if (rescale_p) p <- p / sum(p)
  if (abs(sum(p) - 1) > sqrt(.Machine$double.eps)) {
    stop(sprintf("'p' must sum to 1 (sum = %s); use rescale_p = TRUE to rescale it to p / sum(p).",
                 format(sum(p), digits = 8)))
  }
  list(x = round(x), p = p)
}

# Helper interno para resolver y validar el estadistico y lambda
resolve_stat_lambda <- function(stat, lambda = NULL) {
  stat <- match.arg(stat, c("llr", "pd", "chi2", "pmf"))
  if (!is.null(lambda) && stat != "pd") {
    warning('Parameter lambda is ignored since stat is not "pd"')
  }
  if (stat == "chi2") {
    lambda_val <- 1.0
    stat_label <- "Pearson's Chi-Square"
  } else if (stat == "llr") {
    lambda_val <- 0.0
    stat_label <- "Log-likelihood ratio"
  } else if (stat == "pmf") {
    lambda_val <- NaN
    stat_label <- "Probability Mass Function"
  } else { # "pd"
    if (is.null(lambda)) {
      stop('\'lambda\' must be given when stat = "pd" (e.g. lambda = 2/3).')
    }
    if (length(lambda) != 1L || !is.numeric(lambda) || !is.finite(lambda)) {
      stop("'lambda' must be a single finite real number strictly greater than -1.")
    }
    if (lambda <= -1) {
      stop("'lambda' must be strictly greater than -1.")
    }
    lambda_val <- as.numeric(lambda)
    stat_label <- sprintf("power-divergence (lambda = %s)", format(lambda_val))
  }
  list(stat = stat, lambda = lambda_val, label = stat_label)
}

# Helper interno para acotar n_threads a los nucleos disponibles
resolve_n_threads <- function(n_threads) {
  if (missing(n_threads) || is.null(n_threads) || is.na(n_threads)) n_threads <- 1L
  max_cores <- parallel::detectCores()
  if (is.na(max_cores) || max_cores < 1L) max_cores <- 1L
  n_threads <- as.integer(n_threads)
  if (is.na(n_threads) || n_threads < 1L) {
    stop("'n_threads' must be a positive integer greater than or equal to 1.")
  }
  min(n_threads, max_cores)
}


#' Multinomial test p-value by Fourier series inversion
#'
#' Computes the \pvalue{} of a multinomial goodness-of-fit test,
#' \deqn{p = P\{T(Y) \ge T(x)\}, \qquad Y \sim \mathrm{Multinomial}(N, p), \quad N = \sum_k x_k,}{p = P{T(Y) >= T(x)},   Y ~ Multinomial(N, p),   N = sum_k x_k,}
#' for an additive test statistic \eqn{T}, by summing a truncated Fourier series
#' whose terms are values of the moment-generating function of the statistic.
#' The series is truncated by an adaptive stopping rule, so the result is an
#' approximation whose accuracy depends on the statistic and the instance; always
#' check the returned \code{status}.
#'
#' @param x Vector of observed counts, one per category (non-negative integers,
#'   without missing values). Their sum is the number of trials \eqn{N}.
#' @param p Vector of category probabilities under the null hypothesis, all
#'   strictly positive. They must sum to 1 (up to a tolerance of
#'   \code{sqrt(.Machine$double.eps)}), unless \code{rescale_p = TRUE}.
#'   Default: equiprobable categories.
#' @param stat Test statistic: \code{"llr"} (log-likelihood ratio \eqn{G^2}, the
#'   default), \code{"chi2"} (Pearson's \eqn{\mathcal{X}^2}{X^2}), \code{"pd"}
#'   (Cressie--Read power divergence with parameter \code{lambda}) or
#'   \code{"pmf"} (probability mass function of the multinomial, i.e. the exact
#'   multinomial test). See Details.
#' @param lambda Parameter \eqn{\lambda} of the power-divergence statistic; used
#'   only when \code{stat = "pd"}, and then required (there is no default). Must
#'   be a single finite real number strictly greater than -1 (\eqn{\lambda > -1});
#'   values \eqn{\lambda \le -1} produce an error. A warning is issued if it is
#'   given for another statistic.
#' @param rescale_p Logical; if \code{TRUE}, \code{p} is rescaled to
#'   \code{p / sum(p)}, so it can be given as any vector of positive weights. If
#'   \code{FALSE} (default) and \code{p} does not sum to 1, an error is given.
#'   Same argument and default as \code{rescale.p} in
#'   \code{\link[stats]{chisq.test}}.
#' @param undersampling Positive factor dividing the half-width \eqn{W} of the
#'   Fourier period. The default 1 uses the smallest \eqn{W} for which the series
#'   is exact. Values below 1 enlarge \eqn{W} (still exact, but more terms are
#'   needed); values above 1 shrink \eqn{W} below that minimum, so the series
#'   converges to a wrong value (aliasing). Intended for experimentation only.
#' @param rel_eps Relative tolerance of the stopping rule (\eqn{\ge 0}{>= 0}). Default
#'   0.001. It controls how stable the partial sums must be before the series is
#'   truncated; it is \emph{not} a bound on the error of the returned \pvalue{}.
#' @param B Non-negative integer used by the term-size stopping rule: the series
#'   stops after \code{B} consecutive terms each smaller, relative to the partial
#'   sum, than \code{rel_eps / B}. Default 50; \code{B = 0} uses an internal value.
#' @param max_terms Maximum number of series terms (positive integer). Default
#'   10000. If it is reached before the stopping rule is met, \code{status} is 2.
#' @param max_time Optional time limit in seconds. \code{NULL} (default) means no
#'   limit. When it is reached, \code{status} is 1.
#' @param n_threads Number of threads used to evaluate the series terms (positive
#'   integer, capped at the number of available cores). Default
#'   \code{min(2L, parallel::detectCores())}.
#' @param exact_terms Logical; if \code{FALSE} (default), evaluates the Fourier
#'   terms using the fast Poissonized Cauchy-integral evaluator. If \code{TRUE},
#'   evaluates each term exactly via polynomial convolution.
#' @param precompute Logical; if \code{TRUE} (default), precomputes the FFT plan
#'   when evaluating terms via polynomial convolution (\code{exact_terms = TRUE}).
#' @param verbose Logical; if \code{TRUE}, prints the partial sums and diagnostic
#'   information while running. Default \code{FALSE}.
#' @param ... Advanced options passed to the C engine, for example
#'   \code{print_freq} (how often partial sums are printed when
#'   \code{verbose = TRUE}; default 100) or \code{extrapolate} (0: no
#'   extrapolation; 1: report the extrapolated value; 2: also stop on it;
#'   3: report the median of the deep extrapolation table over the final
#'   window, the default). Unknown names produce a warning.
#'
#' @details
#' \strong{Statistics.} All supported statistics are additive,
#' \eqn{T(y) = \sum_k f_k(y_k)}{T(y) = sum_k f_k(y_k)}, which is what the method requires. With
#' \eqn{E_k = N p_k}:
#' \itemize{
#'   \item \code{"llr"}: \eqn{G^2 = 2 \sum_k y_k \log(y_k / E_k)}{G^2 = 2 sum_k y_k log(y_k / E_k)}.
#'   \item \code{"chi2"}: \eqn{\mathcal{X}^2 = \sum_k (y_k - E_k)^2 / E_k}{X^2 = sum_k (y_k - E_k)^2 / E_k}.
#'   \item \code{"pd"}: \eqn{2 I^\lambda = \frac{2}{\lambda(\lambda+1)} \sum_k y_k [(y_k/E_k)^\lambda - 1]}{2 I^lambda = 2 / (lambda (lambda + 1)) sum_k y_k [(y_k / E_k)^lambda - 1]}
#'     (Cressie and Read, 1984); \eqn{\lambda \to 0}{lambda -> 0} gives \eqn{G^2} and
#'     \eqn{\lambda = 1} gives \eqn{\mathcal{X}^2}{X^2}.
#'   \item \code{"pmf"}: the probability mass function \eqn{P(y)} of the
#'     multinomial under the null hypothesis (exact multinomial test). Small
#'     values are the extreme ones, so the \pvalue{} is \eqn{P\{P(Y) \le P(x)\}}{P{P(Y) <= P(x)}},
#'     the total probability of the outcomes that are at most as likely as the
#'     observed one.
#' }
#'
#' \strong{Which statistics converge.} The \pvalue{} is written exactly as a Fourier
#' series for every additive statistic, but the number of terms needed for a given
#' accuracy depends on the statistic. For \code{"llr"} and \code{"pmf"} the series
#' typically converges in a few hundred to a few thousand terms. For \code{"chi2"},
#' and for \code{"pd"} as \eqn{\lambda} moves away from 0, the values of the
#' statistic lie on or near a lattice and the terms decay much more slowly, so the
#' series often needs many more terms and can fail to converge within
#' \code{max_terms} (\code{status = 2}) or even return a negative value. In that
#' case use \code{\link{pval_exact}} when it is feasible.
#'
#' \strong{Stopping rule and reported value.} The
#' partial sums are accelerated with Wynn's epsilon algorithm (in the safeguarded
#' form of QUADPACK's DQELG) and smoothed with a running median of five. The
#' series stops as soon as either (i) \code{B} consecutive terms are each smaller
#' than \code{rel_eps / B} relative to the partial sum, or (ii) the smoothed
#' extrapolated values vary by at most a relative \code{rel_eps} over a trailing
#' window covering the last half of the terms. Two epsilon tables are kept in
#' parallel: a shallow one, which drives the stopping rule above, and a deep one.
#' With \code{extrapolate = 3} (the default) the reported \pvalue{} is the median
#' of the deep table over the last quarter of the terms, which is markedly more
#' accurate for lattice-like statistics such as \code{"chi2"}; with
#' \code{extrapolate = 2} it is the last smoothed value of the shallow table.
#' The stopping point is the same either way.
#'
#' \strong{Term evaluation.} With \code{exact_terms = FALSE} (default), terms are
#' evaluated via a Poissonized Cauchy-integral evaluator, which is significantly
#' faster on large instances. With \code{exact_terms = TRUE}, terms are evaluated
#' via exact polynomial convolution.
#'
#' \strong{Underflow below double precision.} In standard IEEE 754 64-bit floating-point
#' arithmetic, positive numbers smaller than approximately \eqn{5 \times 10^{-324}}
#' underflow to exact zero. Because multinomial \pvalue{}s are mathematically strictly
#' positive, whenever the true \pvalue{} falls below \eqn{5 \times 10^{-324}}, \code{pval}
#' is returned as \code{NA} and an informative console note is issued. The exact
#' magnitude is retained in \code{log_pval}, which can be exported or evaluated via
#' arbitrary-precision software (e.g. \code{exp(log_pval)}). The series is summed
#' relative to a common magnitude and the \pvalue{} is assembled in logarithms, so
#' \code{log_pval} stays finite far below the range of the floating-point type, on
#' every platform (it does not need \code{__float128}).
#'
#' @return An object of class \code{"multinomfourier"}: a list with components
#' \describe{
#'   \item{x, p}{The input counts and null probabilities (\code{p} after
#'     rescaling, if \code{rescale_p = TRUE}).}
#'   \item{stat_value}{The observed value of the test statistic \eqn{T(x)}.
#'   }
#'   \item{pval}{The computed \pvalue{}, or \code{NA} if underflow occurs (when the
#'     p-value is smaller than \eqn{5 \times 10^{-324}}, below the 64-bit double
#'     precision limit) or if the algorithm did not converge.}
#'   \item{log_pval}{Natural logarithm of the \pvalue{}. When the \pvalue{} is smaller
#'     than \eqn{5 \times 10^{-324}}, \code{pval} is reported as \code{NA} to indicate
#'     that it cannot be stored in 64-bit floating-point format without collapsing to
#'     zero, but \code{log_pval} preserves the exact magnitude without underflow.}
#'   \item{stat}{Name of the test statistic, e.g. \code{"Log-likelihood ratio"}
#'     or \code{"power-divergence (lambda = 0.6667)"}.}
#'   \item{method}{\code{"fourier"}.}
#'   \item{Poissonized}{Logical; \code{TRUE} if the fast Poissonized Cauchy-integral evaluator was used (\code{exact_terms = FALSE}, the default), or \code{FALSE} if exact polynomial convolution was used (\code{exact_terms = TRUE}).}
#'   \item{time}{Total wall-clock time in seconds.}
#'   \item{gamma}{The exponential tilt \eqn{\gamma} applied to the statistic so
#'     that the series terms stay within floating-point range (a saddlepoint
#'     choice).}
#'   \item{time_gamma}{Time in seconds spent choosing \code{gamma}.}
#'   \item{W}{Half-width of the Fourier period, \eqn{\max(s_{\max}, -s_{\min})}{max(s_max, -s_min)}
#'     over the range \eqn{[s_{\min}, s_{\max}]}{[s_min, s_max]} of the statistic minus its
#'     observed value, divided by \code{undersampling}.}
#'   \item{n_terms}{Number of series terms summed.}
#'   \item{status}{\code{0}: the stopping rule was met (the message reads
#'     \code{"Converged"}); \code{1}: \code{max_time} was reached; \code{2}:
#'     \code{max_terms} was reached without meeting the stopping rule, so
#'     \code{pval} is unreliable; \code{3}: the search for \code{gamma} failed;
#'     \code{4}: numerical overflow in the evaluation of the terms; \code{5}: the
#'     first term of the series underflowed, so no \pvalue{} is returned
#'     (\code{n_terms} is 0). With a status
#'     other than 0, \code{pval} is the last value reached or \code{NA}.}
#'   \item{message}{Human-readable version of \code{status}.}
#'   \item{err_rel_ext}{Relative spread of the smoothed extrapolated values over
#'     the final window, i.e. the quantity that rule (ii) compares with
#'     \code{rel_eps}. When the series stopped by rule (i) it can be larger
#'     than \code{rel_eps}.}
#'   \item{err_rel_est}{Estimate of the relative truncation error of the raw
#'     partial sum (not of the extrapolated value that is reported), based on a
#'     random-phase argument; in our tests it tends to underestimate the error.}
#'   \item{n_eff}{Effective number of support points implied by the size of the
#'     late terms; used by \code{err_rel_est}.}
#'   \item{nu_max_ratio}{Largest size of the late transform values relative to
#'     the first one; values near 1 mean the terms are not decaying (a lattice-like
#'     statistic).}
#'   \item{Q}{Number of equispaced points on the saddlepoint circle used to
#'     extract the multinomial coefficient in each term of the series (a
#'     \eqn{Q}{Q}-point trapezoid rule for Cauchy's integral). It is chosen
#'     automatically, by doubling from a power of two until the upper bound
#'     \code{alpha_bar_Q} on the aliasing falls below \eqn{10^{-10}}{1e-10} (or
#'     \code{D_Q} reaches its rounding floor). \code{NA} with
#'     \code{exact_terms = TRUE}.}
#'   \item{D_Q}{Aliasing diagnostic \eqn{D(Q)}{D(Q)}. \eqn{D(Q)}{D(Q)} is a
#'     computable lower bound on \eqn{\alpha(Q)}{alpha(Q)}, which provides a
#'     uniform upper bound on the aliasing error of each Fourier-series term.
#'     For the probability-mass statistic (\code{"pmf"}), \eqn{D(Q)}{D(Q)}
#'     approximates \eqn{\alpha(Q)}{alpha(Q)} to first order. For the
#'     log-likelihood-ratio statistic (\code{"llr"}), \eqn{D(Q)}{D(Q)} remains
#'     a lower bound on \eqn{\alpha(Q)}{alpha(Q)}, but no guarantee of closeness
#'     is available. \code{D_Q} measures an error separate from
#'     the truncation of the series (reported by \code{err_rel_ext} and
#'     \code{err_rel_est}). It is \code{0} when \code{Q} is large enough for the
#'     Cauchy formula to be exact (no aliasing possible), and \code{NA} with
#'     \code{exact_terms = TRUE}.}
#'   \item{c_Q}{\eqn{c(Q)}{c(Q)}: Chernoff bound on the probability that the
#'     total count of the Poissonized sample lies at distance \eqn{2Q}{2Q} or
#'     more from \eqn{N}{N}, relative to the \eqn{m = 0}{m = 0} term at \eqn{2Q}{2Q}.
#'     It is \code{0} when no aliasing is possible, and \code{NA} with
#'     \code{exact_terms = TRUE} or when the series was not run.}
#'   \item{alpha_bar_Q}{Upper bound
#'     \eqn{\bar\alpha(Q) = (D(Q) + c(Q))/(1 - c(Q))}{alpha_bar(Q) = (D(Q) + c(Q))/(1 - c(Q))}
#'     on \eqn{\alpha(Q)}{alpha(Q)}, and therefore on the aliasing error of every
#'     term of the series, for every statistic (in exact arithmetic). \code{D_Q}
#'     and \code{alpha_bar_Q} bracket \eqn{\alpha(Q)}{alpha(Q)}. If the doubling
#'     of \eqn{Q} is stopped at its cap before the target is met, the values
#'     reported are those of the last \eqn{Q} tried (half the one used).}
#'   \item{at_minimum}{\code{TRUE} if the observation attains the minimum of the
#'     statistic. Then \eqn{\gamma^*}{gamma*} does not exist and the p-value is
#'     the probability of the atom \eqn{P(T = T(x))}{P(T = T(x))}, returned with
#'     \code{n_terms = 0}.}
#'   \item{gamma_at_bound}{\code{TRUE} if the search for \eqn{\gamma}{gamma}
#'     stopped at an end of its bracket, so the saddlepoint is not interior.}
#' }
#' The last ten components are diagnostics of the series. The four about
#' truncation (\code{err_rel_ext}, \code{err_rel_est}, \code{n_eff} and
#' \code{nu_max_ratio}) are heuristics, not error bounds. The names \code{Gamma} and \code{Time_gamma} used by earlier
#' versions still work, with a deprecation warning.
#'
#' @references
#' Subiabre, F. and Thraves, C. Efficient computation of \pvalue{}s for multinomial
#' tests. Manuscript.
#'
#' Cressie, N. and Read, T. R. C. (1984). Multinomial goodness-of-fit tests.
#' \emph{Journal of the Royal Statistical Society, Series B}, 46(3), 440--464.
#'
#' @seealso \code{\link{pval_exact}} for the exact \pvalue{},
#'   \code{\link{pval_flexible}} to choose between the two automatically.
#'
#' @examples
#' # Note: Reported p-values and term counts in comments are illustrative and
#' # may vary slightly across versions or due to changes in numerical criteria.
#' p <- c(0.1, 0.2, 0.3, 0.4)
#' x <- c(35, 30, 60, 75)   # N = 200
#'
#' # Log-likelihood ratio
#' fit <- pval_fourier(x, p, stat = "llr")
#' fit
#' fit$pval                 # 0.00688
#' fit$status               # 0: stopping rule met
#' fit$n_terms              # 1208
#'
#' # Probability mass function (exact multinomial test)
#' fit_pmf <- pval_fourier(x, p, stat = "pmf")
#' fit_pmf$pval             # 0.00577
#' fit_pmf$status           # 0: stopping rule met
#'
#' # Power divergence: lambda is required
#' fit_pd <- pval_fourier(x, p, stat = "pd", lambda = 2/3)
#' fit_pd$pval              # 0.00384
#' fit_pd$status            # 0: stopping rule met
#' @export
pval_fourier <- function(x,
                         p = rep(1/length(x), length(x)),
                         stat = c("llr", "pd", "chi2", "pmf"),
                         lambda = NULL,
                         rescale_p = FALSE,
                         undersampling = 1,
                         rel_eps = 0.001,
                         B = 50,
                         max_terms = 10000,
                         max_time = NULL,
                         n_threads = min(2L, parallel::detectCores()),
                         exact_terms = FALSE,
                         precompute = TRUE,
                         verbose = FALSE,
                         ...) {
  xp <- validate_x_p(x, p, rescale_p)
  x <- xp$x
  p <- xp$p
  if (undersampling <= 0) stop("'undersampling' must be strictly positive.")
  if (rel_eps < 0) stop("'rel_eps' must be non-negative.")
  if (B < 0) stop("'B' must be an integer greater than or equal to 0.")
  if (max_terms <= 0) stop("'max_terms' must be a positive integer.")
  if (!is.logical(exact_terms) || length(exact_terms) != 1L || is.na(exact_terms)) {
    stop("'exact_terms' must be TRUE or FALSE.")
  }

  st <- resolve_stat_lambda(stat, lambda)
  threads_val <- resolve_n_threads(n_threads)

  opts <- list(
    method = "fourier",
    stat = st$stat,
    lambda = st$lambda,
    undersampling = as.numeric(undersampling),
    rel_eps = as.numeric(rel_eps),
    max_terms = as.integer(max_terms),
    B = as.integer(B),
    n_threads = as.integer(threads_val),
    exact_terms = as.logical(exact_terms),
    poisson = if (isTRUE(exact_terms)) 0L else 1L,
    precompute = as.logical(precompute),
    max_time = if (!is.null(max_time) && is.finite(max_time)) as.numeric(max_time) else -1.0,
    verbose = as.logical(verbose)
  )
  opts <- c(opts, drop_removed_args(list(...)))

  t0 <- proc.time()
  raw <- .Call(c_run_multfourier, as.double(x), as.double(p), opts)
  elapsed <- (proc.time() - t0)[["elapsed"]]

  build_multfourier_s3(raw, x, p, elapsed, "fourier", st$label, exact_terms = exact_terms)
}

#' Exact multinomial test p-value
#'
#' Computes the exact \pvalue{} \eqn{P\{T(Y) \ge T(x)\}}{P{T(Y) >= T(x)}},
#' \eqn{Y \sim \mathrm{Multinomial}(N, p)}{Y ~ Multinomial(N, p)}, of a multinomial goodness-of-fit
#' test, up to floating-point rounding. Instead of enumerating the support, it
#' prunes whole groups of outcomes using bounds on the statistic (see Details).
#' \code{pval_exhaustive()} is a deprecated alias.
#'
#' @inheritParams pval_fourier
#' @param n_threads Number of threads (positive integer, capped at the number of
#'   available cores). Default \code{min(2L, parallel::detectCores())}.
#' @param max_time Optional time limit in seconds. \code{NULL} (default) means no
#'   limit. The limit is only checked between blocks of values of the first
#'   category, so a run can exceed it by a wide margin; if it is reached,
#'   \code{pval} is \code{NA} and \code{status} is 1.
#' @param verbose Logical; if \code{TRUE}, prints progress information. Default
#'   \code{FALSE}.
#' @param ... Advanced options passed to the C engine. Unknown names produce a
#'   warning.
#'
#' @details
#' The statistics are those of \code{\link{pval_fourier}}. Because the statistic
#' is additive, a dynamic program over the \eqn{(N+1)K} states (category, trials
#' left) first computes the exact minimum and maximum that the remaining
#' categories can add to it, at cost \eqn{O(KN^2)}. Counts are then assigned one
#' category at a time, in decreasing order of probability; whenever the bounds
#' show that every completion of a partial assignment is (or none is) at least as
#' extreme as the observed data, its whole probability is added (or it is
#' discarded) without visiting it. Only partial assignments near the boundary
#' \eqn{T(y) = T(x)} are expanded.
#'
#' The cost still grows quickly with the number of categories \eqn{K}. As a rough
#' guide, in our tests with the log-likelihood ratio on 8 threads, instances with
#' \eqn{K \le 6}{K <= 6} and \eqn{N \le 1000}{N <= 1000} took under five minutes, while \eqn{K \ge 8}{K >= 8}
#' with \eqn{N \ge 500}{N >= 500} did not finish within an hour. For large instances use
#' \code{\link{pval_fourier}}.
#'
#' @return An object of class \code{"multinomfourier"}: a list with components
#' \describe{
#'   \item{x, p}{The input counts and null probabilities (\code{p} after
#'     rescaling, if \code{rescale_p = TRUE}).}
#'   \item{stat_value}{The observed value of the test statistic \eqn{T(x)}.
#'   }
#'   \item{pval}{The exact \pvalue{}, up to floating-point rounding; \code{NA} if
#'     \code{max_time} was reached or if the \pvalue{} is smaller than \eqn{5 \times 10^{-324}}.}
#'   \item{log_pval}{Natural logarithm of the exact \pvalue{}. Preserves the exact
#'     magnitude when \code{pval} is smaller than \eqn{5 \times 10^{-324}} and reported as \code{NA}.}
#'   \item{stat}{Name of the test statistic, e.g. \code{"Log-likelihood ratio"}
#'     or \code{"power-divergence (lambda = 0.6667)"}.}
#'   \item{method}{\code{"exact"}.}
#'   \item{status}{\code{0}: the computation finished; \code{1}:
#'     \code{max_time} was reached before it finished; \code{4}: the accumulated
#'     probability came out zero or not finite, so the \pvalue{} would be wrong;
#'     both \code{pval} and \code{log_pval} are then \code{NA}.}
#'   \item{message}{Human-readable version of \code{status}. For \code{status = 0}
#'     it reads \code{"Converged"}, a label shared with \code{\link{pval_fourier}}.}
#'   \item{time}{Total wall-clock time in seconds.}
#' }
#' The components that describe the Fourier series are also present, so that
#' results of both methods have the same structure, but are always \code{NA}:
#' \code{Poissonized}, \code{gamma}, \code{time_gamma}, \code{W}, \code{n_terms},
#' \code{Q}, \code{D_Q}, \code{c_Q}, \code{alpha_bar_Q}, \code{err_rel_ext},
#' \code{err_rel_est}, \code{n_eff} and \code{nu_max_ratio} (while
#' \code{at_minimum} and \code{gamma_at_bound} are always \code{FALSE}).
#'
#' @seealso \code{\link{pval_fourier}}, \code{\link{pval_flexible}}.
#'
#' @examples
#' # Note: Reported p-values in comments are illustrative and may vary slightly
#' # across versions or due to changes in numerical criteria.
#' p <- c(0.1, 0.2, 0.3, 0.4)
#' x <- c(35, 30, 60, 75)   # N = 200
#'
#' # Log-likelihood ratio
#' fit <- pval_exact(x, p, stat = "llr")
#' fit
#' fit$pval                 # 0.00684
#' fit$status               # 0: computation finished
#'
#' # Probability mass function (exact multinomial test)
#' fit_pmf <- pval_exact(x, p, stat = "pmf")
#' fit_pmf$pval             # 0.00578
#'
#' # Pearson's chi-square
#' fit_chi2 <- pval_exact(x, p, stat = "chi2")
#' fit_chi2$pval            # 0.00294
#' @export
pval_exact <- function(x,
                       p = rep(1/length(x), length(x)),
                       stat = c("llr", "pd", "chi2", "pmf"),
                       lambda = NULL,
                       rescale_p = FALSE,
                       n_threads = min(2L, parallel::detectCores()),
                       max_time = NULL,
                       verbose = FALSE,
                       ...) {
  xp <- validate_x_p(x, p, rescale_p)
  x <- xp$x
  p <- xp$p

  st <- resolve_stat_lambda(stat, lambda)
  threads_val <- resolve_n_threads(n_threads)

  opts <- list(
    method = "exhaustive",
    stat = st$stat,
    lambda = st$lambda,
    n_threads = as.integer(threads_val),
    max_time = if (!is.null(max_time) && is.finite(max_time)) as.numeric(max_time) else -1.0,
    verbose = as.logical(verbose)
  )
  opts <- c(opts, drop_removed_args(list(...)))

  t0 <- proc.time()
  raw <- .Call(c_run_multfourier, as.double(x), as.double(p), opts)
  elapsed <- (proc.time() - t0)[["elapsed"]]

  build_multfourier_s3(raw, x, p, elapsed, "exact", st$label)
}

#' @rdname pval_exact
#' @export
pval_exhaustive <- function(...) {
  .Deprecated("pval_exact")
  pval_exact(...)
}

#' Multinomial test p-value, choosing the method automatically
#'
#' Computes the \pvalue{} with \code{\link{pval_exact}} when \eqn{\log_{10}}{log10} of the
#' support size is strictly less than \code{enum_cutoff}, and with \code{\link{pval_fourier}}
#' when it is greater than or equal to \code{enum_cutoff}.
#'
#' @inheritParams pval_fourier
#' @param enum_cutoff Threshold on \eqn{\log_{10}}{log10} of the support size
#'   \eqn{{N+K-1 \choose K-1}}{choose(N+K-1, K-1)} (the number of possible count vectors). Below it
#'   (\eqn{< \mathrm{enum\_cutoff}}{< enum_cutoff}) the exact method is used; at or above it
#'   (\eqn{\ge \mathrm{enum\_cutoff}}{>= enum_cutoff}) the Fourier method is used. Default 10. See
#'   Details.
#' @param n_threads Number of threads, passed to whichever method is chosen.
#'   Default \code{min(2L, parallel::detectCores())}.
#' @param max_time Optional time limit in seconds, passed to the chosen method.
#'
#' @details
#' The cost of \code{\link{pval_exact}} depends strongly on the observed counts,
#' not only on the support size, and it is highest far in the tail, where small
#' \pvalue{}s are computed. With counts drawn from the null hypothesis it takes
#' about one second on 2 threads at a support of \eqn{10^{12}}{10^12} to \eqn{10^{13}}{10^13}
#' outcomes (log-likelihood ratio, \eqn{K = 5, 6, 7}); with counts far in the
#' tail it can take tens of seconds at a support of \eqn{10^{11}}{10^11} (for example
#' \eqn{K = 6}, \eqn{N = 400}, \eqn{p \approx 10^{-33}}{p ~ 10^-33}). The default
#' \code{enum_cutoff = 10} is a simple, conservative value that keeps the exact
#' method for instances where it is fast in both situations.
#'
#' When the Fourier method is chosen and does not meet its stopping rule
#' (\code{status != 0}), the result is returned as is; there is no automatic
#' fallback to the exact method.
#'
#' @return An object of class \code{"multinomfourier"}, as described in
#' \code{\link{pval_fourier}}; its \code{method} component (\code{"exact"} or
#' \code{"fourier"}) shows which method was used.
#'
#' @seealso \code{\link{pval_fourier}}, \code{\link{pval_exact}}.
#'
#' @examples
#' # Note: Reported p-values in comments are illustrative and may vary slightly
#' # across versions or due to changes in numerical criteria.
#' # Small instance (K = 4, N = 200, about 10^6 outcomes): exact method
#' p <- c(0.1, 0.2, 0.3, 0.4)
#' x <- c(35, 30, 60, 75)
#' fit <- pval_flexible(x, p, stat = "llr")
#' fit
#' fit$method               # "exact"
#' fit$pval                 # 0.00684
#' fit$status               # 0: computation finished
#'
#' # Large instance (K = 8, N = 2000, about 10^19 outcomes): Fourier method
#' x_large <- c(240, 260, 250, 270, 230, 250, 245, 255)
#' fit_large <- pval_flexible(x_large, stat = "llr")
#' fit_large$method         # "fourier"
#' fit_large$pval           # 0.761
#' fit_large$status         # 0: stopping rule met
#' @export
pval_flexible <- function(x,
                          p = rep(1/length(x), length(x)),
                          stat = c("llr", "pd", "chi2", "pmf"),
                          lambda = NULL,
                          rescale_p = FALSE,
                          enum_cutoff = 10,
                          undersampling = 1,
                          rel_eps = 0.001,
                          B = 50,
                          max_terms = 10000,
                          max_time = NULL,
                          exact_terms = FALSE,
                          n_threads = min(2L, parallel::detectCores()),
                          precompute = TRUE,
                          verbose = FALSE,
                          ...) {
  xp <- validate_x_p(x, p, rescale_p)
  x <- xp$x
  p <- xp$p
  if (undersampling <= 0) stop("'undersampling' must be strictly positive.")
  if (rel_eps < 0) stop("'rel_eps' must be non-negative.")
  if (B < 0) stop("'B' must be an integer greater than or equal to 0.")
  if (max_terms <= 0) stop("'max_terms' must be a positive integer.")
  if (!is.logical(exact_terms) || length(exact_terms) != 1L || is.na(exact_terms)) {
    stop("'exact_terms' must be TRUE or FALSE.")
  }

  st <- resolve_stat_lambda(stat, lambda)
  threads_val <- resolve_n_threads(n_threads)

  opts <- list(
    method = "flexible",
    stat = st$stat,
    lambda = st$lambda,
    enum_cutoff = as.numeric(enum_cutoff),
    undersampling = as.numeric(undersampling),
    rel_eps = as.numeric(rel_eps),
    max_terms = as.integer(max_terms),
    B = as.integer(B),
    n_threads = as.integer(threads_val),
    exact_terms = as.logical(exact_terms),
    poisson = if (isTRUE(exact_terms)) 0L else 1L,
    precompute = as.logical(precompute),
    max_time = if (!is.null(max_time) && is.finite(max_time)) as.numeric(max_time) else -1.0,
    verbose = as.logical(verbose)
  )
  opts <- c(opts, drop_removed_args(list(...)))

  t0 <- proc.time()
  raw <- .Call(c_run_multfourier, as.double(x), as.double(p), opts)
  elapsed <- (proc.time() - t0)[["elapsed"]]

  build_multfourier_s3(raw, x, p, elapsed, "flexible", st$label, exact_terms = exact_terms)
}

#' Print method for multinomfourier objects
#'
#' Prints the method, statistic, \pvalue{}, status and total runtime and, for the
#' Fourier method, also the tilt \code{gamma}, the time spent choosing it, the
#' period half-width \code{W} and the number of terms.
#'
#' @param x Object of class \code{"multinomfourier"} returned by
#'   \code{\link{pval_fourier}}, \code{\link{pval_exact}} or
#'   \code{\link{pval_flexible}}.
#' @param ... Additional arguments (currently unused).
#'
#' @return Invisibly returns \code{x}.
#'
#' @examples
#' # Note: Reported p-values in comments are illustrative and may vary slightly
#' # across versions or due to changes in numerical criteria.
#' p <- c(0.1, 0.2, 0.3, 0.4)
#' x <- c(35, 30, 60, 75)
#'
#' # Fourier method: also shows gamma, W and the number of terms
#' fit_fourier <- pval_fourier(x, p, stat = "llr")
#' fit_fourier              # same as print(fit_fourier)
#'
#' # Exact method
#' fit_exact <- pval_exact(x, p, stat = "llr")
#' fit_exact
#' @export
print.multinomfourier <- function(x, ...) {
  cat("Multinomial Goodness-of-Fit Test (MultinomFourier)\n")
  cat("------------------------------------------------\n")
  cat(sprintf("%-16s: %s\n", "Statistic", x$stat))
  if (!is.null(x$stat_value) && !is.na(x$stat_value)) {
    cat(sprintf("%-16s: %s\n", "Statistic value", format(x$stat_value, digits = 8)))
  }
  cat(sprintf("%-16s: %s\n", "p-value", format(x$pval, digits = 8)))
  if (!is.null(x$log_pval) && !is.na(x$log_pval)) {
    cat(sprintf("%-16s: %s\n", "log(p-value)", format(x$log_pval, digits = 8)))
  }
  cat("\nComputation\n")
  cat(sprintf("%-16s: %s\n", "Method", if (!is.null(x$method)) tools::toTitleCase(x$method) else "NA"))
  if (!is.null(x$Poissonized) && !is.na(x$Poissonized)) {
    cat(sprintf("%-16s: %s\n", "Poissonized", if (isTRUE(x$Poissonized)) "Yes" else "No"))
  }
  cat(sprintf("%-16s: %s\n", "Status", x$message))
  if (!is.null(x$gamma) && !is.na(x$gamma)) {
    cat(sprintf("%-16s: %s\n", "Gamma", format(x$gamma, digits = 6)))
  }
  if (!is.null(x$W) && !is.na(x$W)) {
    cat(sprintf("%-16s: %s\n", "W", format(x$W, digits = 6)))
  }
  if (!is.null(x$n_terms) && !is.na(x$n_terms)) {
    cat(sprintf("%-16s: %s\n", "Terms", x$n_terms))
  }
  if (!is.null(x$time_gamma) && !is.na(x$time_gamma)) {
    cat(sprintf("%-16s: %s s\n", "Gamma time", format(x$time_gamma, digits = 4)))
  }
  cat(sprintf("%-16s: %s s\n", "Total time", format(x$time, digits = 4)))
  if (is.na(x$pval) && !is.null(x$log_pval) && !is.na(x$log_pval) && is.finite(x$log_pval)) {
    cat("\nWarning:\nThe p-value is too small to represent as a positive double.\n$pval was set to NA; use $log_pval.\n")
  }
  invisible(x)
}

#' @export
print.multfourier <- function(x, ...) {
  print.multinomfourier(x, ...)
}
