Choosing a form and reading a fit
=================================

Practical advice for fitting Phat to daily returns. The claims rest on
analysis by the package author on the S&P 500 and 17 large US stocks (daily
returns), summarised in :doc:`/evidence/index`. The analysis scripts are not
part of the package; they will be released with a paper in preparation.

Which form to use
-----------------

For returns, fit Phat free, per side: the junction distance is estimated
separately for each tail, and the tail shapes are estimated by likelihood.

.. code-block:: python

   import phat as ph

   truth = ph.Phat(0, 1, 0.08, 0.0, s_left=1.3, s_right=1.1)
   z = truth.rvs(5000, random_state=7)       # stands in for filtered residuals
   res = ph.Phat.fit(z, junction='free', per_side=True)
   print(res.summary())   # table of estimates; xi_right shows "(at bound)"
   print(res.at_bound)    # ('xi_right',)

- **The implied junction** (the default, ``Phat.fit(z)``, as in 1.0) does not
  fit returns: on the residuals of all 18 series it is 353 to 857
  log-likelihood points below Phat free, per side (:doc:`/evidence/fit`). Keep
  it for comparison with 1.0 results, or as the null of a likelihood-ratio
  test against the free junction.
- **One distance** (``junction='free'``) is reasonable when the two
  junctions are close. When they are equal, it lowers the error of a fitted
  shape by about a fifth. When they differ (1.3 and 1.1 body scales, as on the
  residuals), it biases both shapes by 0.04 to 0.07 at every sample size
  (:doc:`/evidence/simulation`). On the 18 series per side was preferred by a
  likelihood-ratio test on 13 (:doc:`/evidence/fit`).

The forms are nested; a likelihood-ratio test decides. On simulated data it
holds its size (2% to 8% at a nominal 5%); against distances of 1.3 and 1.1 it
rejects one distance in 8% of samples at 1,000 points, 34% at 5,000 and 91% at
20,000 (:doc:`/evidence/simulation`).

.. code-block:: python

   import scipy.stats as st

   one = ph.Phat.fit(z, junction='free')
   lr = 2 * (res.llf - one.llf)
   print(round(lr, 2), round(st.chi2.sf(lr, 1), 3))   # 1.28 0.258: not rejected

Reading the fitted shapes
-------------------------

A fitted tail shape is **not a tail-index estimate** unless the data come
from this family. It is fitted to every observation beyond the junction, and
with the junction about one body scale out most of those are shoulder.

- On the 18 residual series the median fitted shapes are 0.078 (left) and
  0.000 (right), with the right shape on the zero bound on 11 series, while
  the asymmetric Student-t (AST) puts the tail indices at 0.189 and 0.140.
  Fitted to samples drawn from those AST fits, Phat free also returns a right
  shape of exactly zero in 297 of 360 samples (:doc:`/evidence/fit`).
- The reverse also holds: AST fitted to Phat samples with shapes 0.08 and 0
  reports indices of about 0.18 and 0.16. Neither family's shape identifies
  the truth; the log-likelihood comparison does (:doc:`/evidence/simulation`).
- A fitted zero is uninformative about small shapes. A true shape of zero is
  fitted as exactly zero in 44% to 59% of samples at every sample size, and a
  true 0.1 in 21% to 29% of 1,000-point samples (:doc:`/evidence/simulation`).
  **A fitted shape of zero is not evidence of a thin tail.**

Junction distances and tail masses
----------------------------------

``s_left`` and ``s_right`` are in units of ``sigma`` from ``mu``. The tail
masses say how much of the sample each tail was fitted to.

.. code-block:: python

   d = res.dist
   print(round(d.s_left, 3), round(d.s_right, 3))     # 1.324 1.126
   print([round(m, 3) for m in d.tail_masses])        # [0.108, 0.151]

On the filtered residuals the median junctions are 1.31 (left) and 1.13
(right) body scales, with 11% and 15% of the data beyond them; on raw returns
they sit closer in, 0.93 and 0.79, with 21% and 26% (:doc:`/evidence/fit`).
A small tail mass leaves few observations for the shape; a distance on its
upper bound leaves almost none and says nothing about that tail's weight.

Standard errors and intervals
-----------------------------

Standard errors come from the observed information and assume independent
draws from the model; ``res.conf_int()`` gives Wald intervals.

- An estimate on a bound (in practice a shape at zero) is listed in
  ``res.at_bound`` and gets no standard error; its interval is ``nan``. The
  errors of the other parameters are computed with it held there, which
  can make them too small: for one stock the reported error of the right
  junction distance was 0.042 against a bootstrap spread of 0.063
  (:doc:`/evidence/fit`).
- Away from zero (true shape 0.2 or more, 5,000 points or more) the intervals
  cover 90% to 97% of the time. Near zero (true shape 0.1 or less, 5,000
  points or fewer) they are too wide: the reported error is 1.1 to 1.8 times
  the actual spread (:doc:`/evidence/simulation`). A Wald interval can also
  cross zero, which the shape cannot.
- Serial dependence makes them too small. Sandwich errors for the shapes,
  which allow for it, were 22% to 39% larger at the median on filtered
  residuals and 37% to 43% on raw returns (:doc:`/evidence/fit`). The package
  does not compute them.

How much data a shape needs
---------------------------

Root mean square error of a fitted shape on data from the model, true shapes
0.1 to 0.5 in the first row and 0.1 to 0.33 in the other two
(:doc:`/evidence/simulation`). At 1,000 points it is larger than
the median left shape fitted on the residuals (0.078).

=================================================  ============  ============  ============
Junctions (mass per tail)                          1,000 points  5,000         20,000
=================================================  ============  ============  ============
1.3 and 1.1 (12% and 17%), as on the residuals     0.09 to 0.15  0.05 to 0.07  0.02 to 0.04
0.85 (25%), as on raw returns                      0.08 to 0.11  0.04          0.02
2.0 (2.7%)                                         0.19 to 0.36  0.12 to 0.15  0.06 to 0.07
=================================================  ============  ============  ============

Which quantiles to trust
------------------------

On data from the model, fitted quantiles at 1% and 0.1% are unbiased from
5,000 points (median error within 2%). The 0.01% quantile is an
extrapolation (beyond the data up to 5,000 points; about two points past it at
20,000): its root mean square error is 9% to 40% at 5,000 and 4% to 17% at
20,000
(:doc:`/evidence/simulation`). It also carries the family's assumption. If
the data come from the AST fitted to the real residuals, Phat free is within
1% at the 0.1% loss quantile and 7% short at the 0.01% loss quantile; from a
Student-t with 3 degrees of freedom it is 25% short there. If the data are a
normal body with Pareto tails, it is the Student-t family that is short.

.. code-block:: python

   print(d.ppf([0.01, 0.001, 0.0001]).round(3))       # [-3.027 -5.29  -8.026]
   print(truth.ppf([0.01, 0.001, 0.0001]).round(3))   # [-3.072 -5.471 -8.415]

In the backtest the per-side fit was not rejected at any loss level but was too
wide in the gain tail at 1% and below (:doc:`/evidence/backtest`).

The two-stage option
--------------------

Passing Hill double-bootstrap shapes as fixed values
(``Phat.fit(z, xi_left, xi_right, junction='free', per_side=True)``) is the
two-stage fit. It is kept for comparison and is not recommended. The Hill
estimator measures the far tail, but the shape is then applied from the
junction, so it reads too high: by 0.11 to 0.17 on the model's own data,
putting the 0.1% quantile 15% to 25% too far out (:doc:`/evidence/simulation`).
On the 18 series it is 10 to 33 log-likelihood points below the likelihood fit
(:doc:`/evidence/fit`). In earlier designs of the rolling backtest it had
0.54 of the expected breaches at 0.1% gain (2,500-day window) and 14% too many
in the loss tail (1,000-day window) (:doc:`/evidence/backtest`).

.. code-block:: python

   xl, xr = ph.two_tailed_hill_double_bootstrap(z, seed=42, pbar_kwargs={'disable': True})
   two = ph.Phat.fit(z, xl, xr, junction='free', per_side=True)
   print(round(xl, 3), round(xr, 3), round(res.llf - two.llf, 1))   # 0.152 0.202 3.6
   print(two.dist.ppf(0.001).round(3))   # -5.642; truth -5.471, true shapes 0.08 and 0

Filter volatility first
-----------------------

Fit the distribution to standardised residuals, not to raw returns: raw
returns cluster in volatility, which the fit and its standard errors ignore.
The backtest used a constant-mean GARCH(1,1) on the last 2,500 returns,
refitted every 20 days, with the results-day rule below, and fitted the
innovation models to all residuals to date with weights halving every 1,250
days (:doc:`/evidence/backtest`). Residual distributions drift, so more
history is not better. On the 17 stocks of the backtest, company results days
mattered more than the choice of innovation model. Scaling the volatility
forecast on those days by a ratio set before the day is a device known from the
literature; in the backtest it raised the log score of every fat-tailed model by about 11 per
1,000 days, against a spread under 1 between those models
(:doc:`/evidence/backtest`).

The filter, the results-day rule and the down-weighted fit are analysis code,
**not part of the package**; ``Phat.fit`` weights all observations equally.
For the package's GARCH forecaster with Phat innovations see
:doc:`/notebooks/phatgarch`.

Checklist
---------

1. Filter volatility first; on single stocks, handle results days.
2. Fit ``Phat.fit(z, junction='free', per_side=True)``; check ``res.converged``.
3. Compare with one distance (likelihood-ratio test) and with Student-t and AST.
4. Check ``res.at_bound`` and ``res.dist.tail_masses``; a shape is not a tail index.
5. Intervals near a zero shape are too wide; with serial dependence, too narrow.
6. Trust quantiles inside the data; treat 0.01% as an extrapolation.
7. Prefer the likelihood fit to the two-stage fit.

Worked fit on S&P 500 returns: :doc:`/notebooks/mle_fit`. Signatures: :doc:`/api`.
