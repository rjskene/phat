# Changelog

All notable changes to `phat-tails` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Every change in
behaviour is listed, because numbers printed in the old README and notebooks
change.

## [Unreleased]

No change in behaviour. Documentation only.

### Documentation
- New page "Guide": which form of the fit to use on returns, how to read the
  result (fitted shapes, estimates on a bound, standard errors) and what the
  model should not be used for.
- New section "Evidence", four pages reporting work by the package author
  with 1.1.0:
  - a fit comparison on 18 daily return series (the S&P 500 and 17 large US
    stocks) against the normal, Student-t, asymmetric Student-t and
    body-plus-Pareto models;
  - a simulation study of the likelihood fit, on samples from the family and
    from other families;
  - a rolling backtest of value at risk and expected shortfall.

  The negative results are stated with the rest: the implied junction does not
  fit returns, the free junction fits about as well as Student-t and slightly
  worse than the asymmetric Student-t in sample, it fails in the gain tail of
  the backtest, and the two-stage (Hill first) fit overstates far quantiles.
- README reworked around the free junction, with the main results and links to
  the guide and the evidence pages.
- Notebook text brought in line with the evidence. No notebook was re-run.
- Docstrings of `Phat.fit`, `fit_phat`, `PhatFitResult` and
  `two_tailed_hill_double_bootstrap`: notes on reading a fit (a fitted shape is
  not a tail-index estimate, a shape of zero is not evidence of a thin tail,
  standard errors near zero and on a bound, the bias of the two-stage fit).
  `Phat.fit` no longer says that every variant reports standard errors: an
  estimate on a bound has none.
- `CONTRIBUTING.md`: how to report a problem, how to run the checks, and a
  support statement.

## [1.1.0] - 2026-11-27

Nothing changes for existing code: every default
gives the 1.0.0 result, and the full 1.0.0 test suite passes unchanged.

### Added
- **A free junction.** In 1.0.0 the junction between the Gaussian body and a
  generalized Pareto tail is implied by the tail shape, because both pieces of
  a hybrid Pareto component carry the same multiplier `1 / gamma`. The Pareto
  piece may now carry its own multiplier `lam`. Continuity of the density and
  of its slope at a junction `s` body scales from the centre give
  `b = sigma (1 + xi) / s`, `lam = (1 + xi) phi(s) / s` and
  `gamma = Phi(s) + lam`; `lam = 1` is the implied junction. The density stays
  continuously differentiable. The one-tailed hybrid with unequal weights is
  that of Debbabi, Kratz and El Asmi (2015).
  - `Phat(mu, sigma, xi_left, xi_right, s_left=..., s_right=...)`. Either
    distance may be left out, which keeps the implied junction on that side.
    New read-only attributes `s_left`, `s_right`, `lam_left`, `lam_right` and
    `junction` (`'implied'` or `'free'` per side).
  - `CarBenRight`, `CarBenLeft` and `CarBenHybrid` take `s=...`; giving both
    `sigma` and `a`, or `a` and `s`, also defines a free junction. New
    attributes `lam`, `junction` and `implied_s`.
  - All distribution functions, quantiles, random draws, moments and expected
    shortfall hold for a free junction and are tested against an independent
    implementation and quadrature.
- **Junction estimation in `Phat.fit` / `fit_phat`.** `junction='free'`
  estimates the junction with the other parameters: one distance `s` for both
  sides by default, or `s_left` and `s_right` with `per_side=True`;
  `s_left=..., s_right=...` holds given distances fixed. All combine with fixed
  tail shapes (the two-stage estimator). The search is bounded to
  `0.05 <= s <= 5` and, when no `start` is given, run from three starting
  distances. `PhatFitResult` gains `junction` and `per_side`; `all_params` and `dist` carry
  the junction distances when they were estimated or given.

### Changed
- `CarBenRight(xi, mu, sigma, a)` with **both** `sigma` and `a` used to raise
  `ValueError`; it now builds the hybrid with a free junction at `a`. Giving
  neither, or `s` alone, or all three still raises.
- `CarBenBase.s` is an attribute instead of a property. Its value for the
  implied junction is unchanged.
- The `statsmodels` backend of `Phat.fit` fits the implied junction only and
  raises `ValueError` when asked for anything else.

### Documentation
- `thephat` notebook: new section "A Free Junction" with the derivation in the
  notebook's notation; step 4 now states `z = (1 + xi)^2 / (2 pi)`, which was
  missing.
- `mle_fit` notebook: new section "Estimating the junction" on S&P 500 returns.
- README and references: the free junction and its sources.

## [1.0.0] - 2026-11-26

The first release since 0.0.11. It is a breaking release: numbers change
(0.0.x returned wrong quantiles, random draws, means, variances and GARCH
forecasts), the sign convention of `xi` changes, several names change, and
the TensorFlow module is removed.

### Removed
- **`phat.learn`, the TensorFlow module, and with it the `learn` extra.**
  `PhatNet`, `PhatNetBeta`, `PhatLoss`, `PhatMetric`, `DataSplit`, the
  Gaussian network `phat.learn.normnet.DN` and the TensorFlow Probability
  copy of the distribution (`Phat4TF`) are gone. Asking for `phat.PhatNet`,
  `phat.PhatLoss`, `phat.PhatMetric`, `phat.DataSplit` or `phat.learn` raises
  an `AttributeError` that points at `Phat.fit`. Reasons:
  - the network was fed zeros, so its output was four constants and training
    was gradient descent on `mu`, `sigma` and the two tail shapes.
    `Phat.fit(values, xi_left=..., xi_right=...)` fits the same model by
    maximum likelihood, with standard errors, and needs SciPy only;
  - the code did not run on current TensorFlow (it relied on Keras 2
    internals that Keras 3 removed);
  - `PhatLoss` was `NLL / (1 + tail error)`. When the negative log-likelihood
    is positive (data on a scale of about 1 or more) a larger tail error
    lowers that loss;
  - the likelihood was computed for every observation against every row of
    parameters in the batch, which is correct only while all rows are equal;
  - the TensorFlow density had `1e-10` added to it and returned `z` instead
    of `exp(-z) / b` for an exponential tail (`xi = 0`).
- `phat.bootstrap.tf`, a TensorFlow version of the Hill double bootstrap that
  nothing used. It discarded the result of every update to its error arrays,
  so the bootstrap error was `nan` throughout and the threshold was always
  `k = 2`. `phat.bootstrap.numpy` is the working implementation.
- The `nn_fit` notebook ("Neural Networks") and its result files, which
  documented `PhatNet`.

### Fixed
- `Garchcaster` forecasts were wrong except for a constant-mean GARCH(1,1) built
  with `use_backcast=False`. On identical innovations a forecast built from a
  fitted `arch` model now equals that model's own simulation forecast to
  machine precision (tested for zero, constant and AR means with GARCH(1,1),
  (1,2), (2,1) and (2,2)). Five separate defects:
  - the default `use_backcast=True` replaced the last residuals with a
    weighted average of the *squared* residuals at the *start* of the sample,
    which was then squared again; the first forecast variance was wrong. The
    argument is deprecated and has no effect; a forecast always starts from
    the last residuals and conditional volatilities;
  - with more than one lag, coefficient `k` multiplied lag `maxlag + 1 - k`
    instead of lag `k`, and after the first step every lag held the newest
    value (the histories were overwritten before they were shifted);
  - the AR recursion started from the standardized residuals of the GARCH fit
    instead of the observed series (`arch` models) or the series the ARMA was
    fitted to (`pmdarima` models);
  - for a fitted `arch` GARCH with different numbers of ARCH and GARCH terms
    the two sets of coefficients were mixed up (`arch` calls the number of
    squared-residual lags `p`; this package, like Bollerslev, calls it `q`);
    a zero-mean `arch` model had its `omega` read as the mean;
  - a `pmdarima` model always contributed its first five parameters, so an
    order with `m + n > 4` lost coefficients and one fitted without an
    intercept had its first AR coefficient read as the constant.

  Models the recursion cannot represent now raise `NotImplementedError`
  instead of giving wrong numbers: asymmetric (GJR), power and exponential
  GARCH, HAR and non-consecutive AR lags, exogenous regressors, and
  differenced or seasonal ARIMA. The docstring now states the model, the
  parameter order and what each history must contain (`y` is the series being
  forecast, not standardized residuals). When both a `pmdarima` and an `arch`
  model are given, the constant of the `arch` model (fitted to the ARMA
  residuals) is still not used; this is now documented.
  The two models must end on the same observation, since the series comes
  from one and the residuals and volatilities from the other; a mismatch
  raises `ValueError`.
- `Phat.std_rvs` divided the draws by the standard deviation without
  subtracting the mean, so Phat innovations in a `Garchcaster` forecast had a
  non-zero mean whenever the two tail shapes differed (about -0.02 standard
  deviations a day for shapes 0.24 and 0.17, some 4% a year of drift on the
  S&P 500 example). It now returns `(x - mean) / std`. A frozen `scipy.stats`
  distribution passed as `dist` is still sampled as given; the docstring says
  it must already be standardized.
- `Garchcaster` kept `resids[:-maxlag:]` (everything but the last `maxlag`
  values) as its residual history when `use_backcast=False`; it now keeps the
  last `maxlag` residuals. `Garchcaster.dist` is documented to return `None`
  when no innovation distribution was given (Gaussian innovations); the dead
  `NotImplementedError` expression there is gone.
- `Phat.fit` results name their parameters `mu`, `sig`, `xi_l`, `xi_r`
  (previously `const`, `par0`, ...) and report the right degrees of freedom.
- `Phat.ppf` returned the weighted average of the two component quantile
  functions, which is not the quantile of a mixture. It is now the root of the
  mixture CDF (vectorised, safeguarded Newton with a guaranteed bracket). For
  `Phat(0, 1, 0.2, 0.25)` the 1% quantile moves from -10.01 to -13.86 and the
  99.9% quantile from 23.58 to 35.49.
- `Phat.rvs`, `Phat.std_rvs` and `PhatStack.rvs` sampled through the wrong
  `ppf`. They now draw a component with probability `p` and invert that
  component's CDF; the Kolmogorov-Smirnov distance to the model's own CDF at
  n = 200,000 drops from 0.046 to about 0.002.
- `CarBenRight.mean/var`, `CarBenLeft.mean/var`, `Phat.mean/var/std` omitted the
  body weight `Phi(s)`, passed unstandardised bounds to `truncnorm` (wrong
  whenever `mu != 0` or `sig != 1`) and took the mixture variance as the mean
  of the component variances. `Phat(0, 1, 0.2, 0.25)` now reports mean 0.0778
  and standard deviation 4.905 (previously 0.0796 and 3.793);
  `Phat(2, 2, 0.2, 0.2)` mean 2.000 and sd 9.206 (previously 3.370 and 6.987).
  The mean is `inf`/`-inf`/`nan` when a tail has `xi >= 1` and the variance is
  `inf` when a tail has `xi >= 1/2`.
- `CarBenBase._calc_b_w_a` (component built from the junction `a` instead of
  `sig`) returned the wrong GPD scale. Not in the review brief; found while
  rewriting the components.
- `CarBenHybrid(xi=...)` by keyword raised `IndexError` because the
  positional check `len(args) >= 0` was always true; a negative keyword `xi`
  also never flipped sign. Keyword and positional construction now agree, and
  integer / NumPy scalars are accepted for `xi`.
- `CarBenRight.isf(1.0)` (and so `CarBenLeft.ppf(1.0)`) could return a large
  finite number instead of `-inf` / `inf` through rounding in
  `gamma * p - Phi(s)`; the body branch is now `body.ppf(gamma * (1 - p))`.
- `GarchcastResults.plot(kind='price')` and `plot(kind='end_price')` never
  worked: `p` and `n` were read from the wrong positions (`NameError` when
  omitted) and the `show_chart` flag was dropped by `argsetter`, so the price
  simulation returned two values where three were unpacked. Both now take
  `p=` (starting price) and `n=` (paths) as keywords.

### Added
- Test suite (`pytest`, 215 tests): density integrates to one, CDF monotone with
  the right limits, `ppf(cdf(x)) = x`, sampler Kolmogorov-Smirnov against the
  model CDF, moments and expected shortfall against quadrature, location-scale
  behaviour, C1 continuity at the junctions, moment-existence rules, the
  reference tables from the review, maximum-likelihood parameter recovery, a
  Hill double-bootstrap regression on a committed text fixture
  (`tests/fixtures/student_t3_n1500.csv`), and `Garchcaster` tests (array
  constructor, GARCH recursion by hand, `arch` integration and a forecast smoke
  test). An independent quadrature oracle lives in `tests/oracle.py`.
- GitHub Actions workflow: ruff and mypy; pytest on Linux, macOS (Apple
  Silicon) and Windows for Python 3.11-3.13 with the `dev` extras; and a
  core-only job that installs nothing but NumPy and SciPy.
- `two_tailed_hill_double_bootstrap(..., seed=...)` and
  `phat.bootstrap.seed_bootstrap` make the resampling reproducible (the Numba
  and pure-Python paths use different streams).
- `Phat.sf`, `logsf`, `logcdf`, `logpdf` computed from the GPD and Gaussian
  pieces directly, finite and accurate far into both tails (`sf` was `1 - cdf`).
- `Phat.isf`, `Phat.stats`, `Phat.expected_shortfall(q, tail=...)` (alias
  `es`), accessors `Phat.junctions`, `Phat.body_mass`, `Phat.tail_masses`;
  component accessors `s`, `body_mass`, `tail_mass`, `isf`, `logpdf`,
  `logcdf`, `logsf`, `lower_partial_mean`, `upper_partial_mean`.
- `rvs` on all classes accepts `random_state` (`None`, int,
  `numpy.random.Generator` or `RandomState`); `seed=` is kept as an alias.
- `Phat` validates its parameters: `sig > 0`, `xi_l, xi_r >= 0`, `p` two
  non-negative weights summing to 1.
- `phat.fit.fit_phat` and `phat.fit.PhatFitResult`: maximum-likelihood fit
  with `scipy.optimize` (L-BFGS-B) that needs NumPy and SciPy only. Full
  four-parameter fit, or `mu, sig` with `xi_l, xi_r` fixed (the two-stage
  estimator), optionally with fixed mixture weights `p`. The result carries
  `params`, `names`, `bse` (standard errors from the inverse observed
  information, a finite-difference Hessian at the optimum), `cov`, `llf`,
  `nobs`, `aic`, `bic`, `conf_int()`, `summary()` and `dist` (the fitted
  `Phat`). Standard errors agree with the `statsmodels` wrapper to three
  decimals on a 5,000-point sample and the fit is about four times faster.
- `Garchcaster.forecast` and `_sample_innovs` accept `random_state`
  (`None`, int, `numpy.random.Generator` or `RandomState`) like `rvs`;
  `seed=` stays as an alias. `forecast(innovs=...)` checks the array has shape
  `(iters, periods)`.
- `GarchcastResults.plot(kind='price', random_state=...)` picks the displayed
  paths reproducibly.
- `Phat.fit` reports no standard error for an estimate that sits on a bound
  of the search (a tail shape at `xi = 0`, the usual case on equity returns).
  The Wald standard error is not valid there, and after `Phat` began to accept
  negative shapes the fit printed a finite number for it. `PhatFitResult` has
  a new `at_bound` attribute naming such estimates, `summary()` marks them
  `(at bound)`, and the standard errors of the other parameters are computed
  with the bound ones held fixed.
- `PhatFitResult.summary()` columns line up for `xi_left` / `xi_right`, and
  fixed shapes print to six decimals.
- The Hill double bootstrap no longer emits tqdm's "IProgress not found"
  warning in Jupyter when `ipywidgets` is missing.
- `phat.bootstrap`, `phat.fit`, `phat.tseries` and `phat.utils`
  are reachable as attributes again (`ph.bootstrap.numpy.dbl_bs`), as they
  were when 0.0.x imported everything eagerly. They are still imported only
  on first use.

### Documentation
- The documentation builds from the installed package with current Sphinx and
  the released `nbsphinx` (the vendored copy of `nbsphinx` 0.7.1 in
  `docs/ext` is removed). Notebooks are executed ahead of the build and
  committed with their outputs; the build does not run them. The API page
  lists the distribution classes, the fit functions and the forecaster.
- Claims removed or corrected, in the README and the notebooks:
  - Phat is no longer described as one of "only two candidates" for
    two-tailed data. The asymmetric Student-t families, the two-tailed
    generalized Pareto mixtures of the R package `evmix` and the three-piece
    model of Debbabi, Kratz and Mboup are cited as prior art.
  - Phat is no longer said to "improve upon" kernel-body methods.
  - The "Gaussian body" is now described with its size: 18% to 28% of the
    probability lies between the two junctions for tail shapes in [0, 1].
  - The two-sided mixture is attributed to Julie Carreau's 2007 PhD thesis
    (Université de Montréal, §3.2 and §4.5), which proposes mixing hybrid
    Pareto components with their reflections and applies it to S&P 500
    returns. The earlier text said it had been suggested "though not
    implemented".
  - `sigma` is stated to be a scale parameter and not the standard deviation
    (about 4.6 `sigma` at a shape of 0.2 in both tails), and Phat with both
    shapes at 0 is stated not to be Gaussian.
- `moments.ipynb`: the quantile section described the Phat quantile as the
  weighted average of the component quantiles, and the moments section used
  the truncated-normal moments without the weight of the Gaussian piece.
  Both are rewritten to match the corrected code (quantile as the root of
  the mixture CDF; component moments from the Gaussian piece and the
  generalized Pareto tail; mixture variance including the spread of the
  component means) and checked there against numerical integration.
- `intro.ipynb` and `README.md` rewritten on the new argument names, with
  seeded draws and outputs from the corrected code. The README lists the
  optional extras in place of the 2021 pinned dependency list, and has a
  short section on upgrading from 0.0.x.
- The notebooks no longer download prices. `docs/data/` holds the daily
  returns of the S&P 500 (`^GSPC`, 1950-01-04 to 2026-11-24) and of KO, with
  a README giving the source, the date of the download and the method.
- Every notebook is re-run on the corrected code with fixed
  seeds: `intro`, `moments`, `thephat`, `mle_fit`, `fattails`, `demo`,
  `dblbs`, `garch` and `phatgarch`. Their text is rewritten from the new
  outputs. What changed in substance:
  - `mle_fit`: the four-parameter maximum-likelihood fit to S&P 500 returns
    puts both tail shapes on the lower bound of zero; the Hill double
    bootstrap gives 0.32 and 0.33. The page reports both and the implied
    standard deviations.
  - `demo` and `phatgarch` fit with `Phat.fit` (Hill tail shapes, then
    location and scale by maximum likelihood) instead of `PhatNet`, and each
    has a table comparing the two-stage Phat, the full-MLE Phat, a Student's
    T and a Gaussian on the GARCH residuals. Student's T has the highest
    log-likelihood on both data sets and the two-stage Phat the lowest; the
    two-stage Phat implies a standard deviation of 1.7 to 2.1 where the
    residuals have 1.0. The earlier statements that the Phat fits these
    residuals better than the Gaussian, that an Anderson-Darling test "cannot
    reject" it (the test rejects both; the statistic was misread), and that
    its forecasts are more "natural" or "realistic" are removed.
  - `phatgarch`: forecasts are from the corrected `Garchcaster` (see Fixed).
    The page now shows the Gaussian forecast beside the Phat one, the
    one-year returns of the index since 1950 for scale, and the share of
    simulated paths with a daily return below -100%, which the model allows
    and a price does not. The scaling passages and the PhatNet section are
    gone, and the skewed-T section uses the skewed-T fit (it used the T fit).
  - `garch`: the manual `Garchcaster` example passed the mean of the GARCH
    fit as a variance parameter and the ARMA residuals as the series; both
    are corrected. The feed-forward example took the square root of the
    volatility twice. The timing comparison with `arch` is re-measured (the
    two are now about equally fast).
  - `fattails`: the 90-year window is replaced by windows the 1950-2026
    sample can supply.
  - `dblbs`: the two tables of simulation results were produced with the
    0.0.x sampler. `docs/notebooks/dbs_tests.py` regenerates them with seeds,
    and both are regenerated. The conclusion changes from "fairly consistent"
    to a stated bias: the Hill double bootstrap over-estimates small tail
    shapes (by about 0.1 at a true shape of 0.1 or 0.2, even with 200,000
    observations) and under-estimates a shape of 5 by about 0.4.
- `pmdarima` is listed in the `docs` extra, for the ARMA fits in `garch` and
  `phatgarch`. It is not a dependency of the package.

### Changed
- **Argument and attribute names (old names deprecated, still working).**
  Positional calls are unaffected: the order of every signature is the same.

  | 0.0.x | now | where |
  |---|---|---|
  | `sig` | `sigma` | `Phat`, `CarBenRight`, `CarBenLeft`, `CarBenHybrid` |
  | `xi_l`, `xi_r` | `xi_left`, `xi_right` | `Phat`, `Phat.fit`, `fit_phat` |
  | `p` | `weights` | `Phat`, `PhatStack`, `Phat.fit` |
  | `rtail=True` / `False` | `tail='right'` / `'left'` | `CarBenHybrid` |
  | `iters`, `periods` | `n_paths`, `horizon` | `Garchcaster`, `Garchcaster.forecast`, `GarchcastResults` |
  | `iters` | `n_runs` | `two_tailed_hill_double_bootstrap` |
  | `rets` | `gross_returns` | `GarchcastResults` (it is `1 + values/100`, the price relative, not a return) |

  - The old keywords and the old attributes (`dist.sig`, `dist.xi_l`,
    `dist.xi_r`, `dist.p`, `cast.iters`, `cast.periods`, ...) keep working
    for one release and emit a `DeprecationWarning` attributed to the
    calling line. Passing an old and a new name together is a `TypeError`.
  - `Phat.params` keys are `mu, sigma, xi_left, xi_right, a_left, a_right,
    b_left, b_right`; the old keys (`sig`, `xi_l`, `a_l`, ...) still resolve
    with a warning. `Phat.PARAM_NAMES` lists the new names.
  - Fit results name their parameters `mu, sigma, xi_left, xi_right`
    (`PhatFitResult.names`, `params_dict`, `fixed`, and the `statsmodels`
    backend's `exog_names`).
- **Sign convention of `xi` (breaking, with a one-release shim).** `xi` is
  now always the shape of the generalized Pareto tail: positive for a heavy
  tail, zero for an exponential tail, `-1 < xi < 0` for a bounded tail. The
  side is chosen separately, by `CarBenRight` / `CarBenLeft` or by
  `CarBenHybrid(xi, mu, sigma, tail='right'|'left')`.
  - In 0.0.x `CarBenHybrid(-0.25, mu, sig)` meant "left tail with shape
    0.25". That call still returns the same object in this release but emits
    a `FutureWarning`; in the next release it will be a bounded *right* tail.
    Write `CarBenHybrid(0.25, mu, sigma, tail='left')` or
    `CarBenLeft(0.25, mu, sigma)`.
  - With a side given (`tail=`, or the deprecated `rtail=`), a negative
    `xi` is already the bounded tail on that side. `CarBenHybrid(-0.25, mu, sig, rtail=False)` used to raise
    `ValueError` and `CarBenHybrid(-0.25, mu, sig, rtail=True)` used to
    return a left tail with shape 0.25.
  - `Phat(mu, sigma, xi_left, xi_right)` accepts shapes `> -1` (previously
    `>= 0`). Every existing call is unchanged. A component with a negative
    shape has a GPD tail that ends at `a + b/|xi|`; the mixture stays
    supported on the whole line through the other component's Gaussian body.
    All methods are checked against the quadrature oracle for bounded tails.
    `Phat.fit` still searches `0 <= xi <= 10`.
  - `CarBenHybrid` has an explicit signature `(xi, mu, sigma=None, a=None,
    tail='right')` instead of `*args, **kwargs`.
- Packaging moved to a single `pyproject.toml` (`setup.py`, `setup.cfg`,
  `requirements.txt` and `docs/_dev_requirements.txt` removed). Core
  dependencies are `numpy>=1.25` and `scipy>=1.11` only; `requires-python`
  is `>=3.11` (the oldest CPython still supported upstream). Everything else
  is an extra: `fit` (statsmodels), `speed` (numba, tqdm), `garch` (arch,
  pandas), `plot` (matplotlib), `docs`, `dev`,
  `all`. `pmdarima` is no longer a dependency; a fitted `pmdarima.ARIMA` is
  still accepted by `Garchcaster` through duck typing.
- Project URL corrected to `https://github.com/rjskene/phat` and the licence
  classifier to MIT, matching `LICENSE`.
- `phat.tseries` and `phat.bootstrap` import without Numba, `arch`, tqdm,
  pandas or matplotlib: the JIT decorators fall back to plain Python, fitted
  `arch` and `pmdarima` models are recognised by duck typing (neither package
  is imported), the progress bar becomes a plain `range`, and matplotlib is
  imported inside the plotting methods.
- Source is formatted to pass `ruff` (E, F, W, I, B, UP) and `mypy` (lenient:
  implicit Optional allowed). `phat.tseries` is fully typed:
  `MEAN`/`VOL` store parameters as float arrays and orders as `(int, int)`
  tuples, `Garchcaster` raises `ValueError` (instead of `UnboundLocalError`)
  when neither parameters nor a fitted model are given.
- `Garchcaster` with no innovation distribution draws Gaussian innovations with
  `numpy.random.default_rng(seed)` instead of a Numba loop that ignored `seed`.
  A `Phat` innovation distribution is sampled with the exact unit-variance
  sampler `Phat.std_rvs(random_state=...)` (the fixed component-then-inverse
  CDF sampler above), so GARCH forecasts with Phat innovations no longer
  inherit the old `ppf` error.
- `Phat.fit(values, xi_l=None, xi_r=None, p=None, *, backend='scipy',
  **kwargs)` returns a `PhatFitResult` by default and no longer needs
  `statsmodels`. `backend='statsmodels'` returns the former
  `GenericLikelihoodModel` results object (needs the `fit` extra). The old
  call `Phat.fit(x, xi_l, xi_r)` still works; `res.params` is now a NumPy
  array rather than a pandas Series, so index by position or use
  `res.params_dict`.
- `PhatFit` moved to the new module `phat.fit`, which is the only module that
  imports `statsmodels`; `phat.dists.PhatFit` and `phat.PhatFit` still resolve
  to it lazily.
- `two_tailed_hill_double_bootstrap` accepts any array-like, no longer calls
  `np.seterr` globally (uses `np.errstate`), and no longer uses a mutable
  default for `pbar_kwargs`. Its docstring credits the `tail-estimation`
  code (Voitalov et al., MIT) it was adapted from.
- `.readthedocs.yaml` builds on Python 3.12 with the `docs` extra;
  `docs/conf.py` reads the version from package metadata and points the
  repository link at `rjskene/phat`.
- Distribution methods return NumPy scalars for scalar input and arrays of the
  input's shape otherwise (SciPy convention). Previously a scalar input gave a
  shape-`(1,)` array, so `dist.cdf(3)[0]` must become `dist.cdf(3)`.
- Random draws use `numpy.random.default_rng`; sequences for a given seed differ
  from 0.0.x.
- `CarBenLeft` is implemented as the reflection of `CarBenRight` about `mu`.
- `Phat.nll` and `Phat.loglike` are per observation and go through `logpdf`.
- `statsmodels` is imported only when `Phat.fit(..., backend='statsmodels')`
  or `phat.fit.PhatFit` is used.
- `PhatFit.nloglikeobs` returns `inf` for infeasible parameters instead of
  raising.
- `import phat` no longer imports TensorFlow, `arch`, `pmdarima` or Numba.
  `phat.bootstrap` and `phat.tseries` load on first use of
  `two_tailed_hill_double_bootstrap`, `Garchcaster`, etc.
- `phat.utils` no longer imports pandas or matplotlib at module level.
  `arrayarize` accepts any object with a `to_numpy` method.

### Removed
- `tests/test_garchcast.py` and its nine pickled fixtures (fitted `arch` and
  `pmdarima` objects from 2021 that no current library version can unpickle).
  The replacement fits the model from `tests/yelp_returns.csv` at test time.
- `phat/thold.py`, which installed the R package `POT` at import time and was
  listed in `.gitignore` while still tracked. It was never exported by the
  package.
- `docs/notebooks/pot.ipynb` and `docs/notebooks/phatstack.ipynb`. Both
  imported modules that are not part of this package (an R bridge and a
  private options library) and could not be run. `pot_ref.ipynb`, the
  peaks-over-threshold reference page, stays.
- `docs/ext/custom_nbsphinx.py` (see Documentation).
