Backtest: one-day value-at-risk and expected shortfall
======================================================

This page reports a rolling out-of-sample backtest of one-day value-at-risk
(VaR) and expected shortfall (ES) on daily stock returns, with Phat free
against standard tail models. The in-sample fit comparison is in
:doc:`fit` and the simulation study in :doc:`simulation`; :doc:`index` gives
the overview. The analysis is by the package author. The analysis scripts are
not part of the package and will be released with a paper in preparation.

In short: in the loss tail Phat free, per side is not rejected and does not
differ by score from the asymmetric Student-t (AST) or GPD tails once the
tests allow for stocks breaching on the same days. In the gain tail it is too cautious at 1%, 0.5%
and 0.1% and is rejected there, where AST and GPD tails are not. The largest
single improvement in the backtest came from the volatility filter on company
results days, not from the choice of innovation model.

Design
------

**Data.** 17 large US stocks, daily returns: KO, IBM, GE, XOM, JNJ, PG, DIS,
BA, CAT, MRK (from 1962), F, WMT (1972), JPM, INTC, AMD, AAPL (1980), MSFT
(1986), all to 24 November 2026. Split-adjusted closes, dividends not included,
simple returns in percent. The S&P 500 was in the earlier designs but not in
the main one, because an index has no results days.

**Rolling re-estimation.** Every 20 trading days a constant-mean GARCH(1,1) is
fitted by Gaussian quasi-likelihood to the last 2,500 returns. Each innovation
model is fitted to all out-of-sample standardised residuals to date, with the
weight of a residual halving every 1,250 trading days. For each of the next 20
days the one-day volatility forecast and the fitted innovation model give VaR
and ES. Nothing from the forecast day or later is used. In all, 205,376
one-day forecasts on 13,833 dates (10 to 17 stocks a day).

**Results-day rule.** On a company results day (the date of the company's
8-K filing under Item 2.02, available from late 2004; a filing after the
16:00 New York close counts for the next trading day) the forecast
volatility is multiplied by a ratio *m*, and the day's return is divided by
*m* before it enters the variance recursion and later GARCH fits. *m* is set
before the day: the stock's mean absolute residual on its last 20 results
days over that on its last 1,250 other days, never below 1. The rule was fixed
before any forecast was scored and was not tuned. Its median is 2.36 in 2005
to 2014 and 3.22 in 2015 to 2026.

This is a known device, not a new one. Scaling the variance on a scheduled
announcement day and running the GARCH recursion on the deflated shock is in
Jones, Lamont and Lumsdaine (1998) for macroeconomic releases, and Donders and
Vorst (1996) describe it for company news. What is measured here is its effect
in a single-stock VaR backtest, with the multiplier set before each day.

**Innovation models.** Normal; Student-t; AST (Zhu and Galbraith); GPD tails
(McNeil and Frey); Phat free with one junction distance
(``Phat.fit(z, junction='free')``); and Phat free, per side
(``junction='free', per_side=True``), the headline model. All are fitted by
likelihood. Earlier designs also ran the implied junction (the 1.0.0 form)
and a two-stage fit; see `What did not hold up`_.

**Levels.** 0.1%, 0.5%, 1% and 2.5%, in the loss tail and in the gain tail.

**Scores and tests.** Coverage by breaches over expected, with Kupiec's test
per stock; the quantile (pinball) score; the FZ0 joint VaR–ES score (Patton,
Ziegel and Chen 2019); the log score of the whole density; Diebold–Mariano
tests of score differences; and the McNeil–Frey one-sided bootstrap test of
the ES residuals. The test formulas were checked against their sources.

**Why pooled tests use the date as the unit.** Stocks breach on the same days,
so a pooled breach count varies far more than a binomial count. Leaving out
the normal, its variance is 2.4 to 3.5 times the binomial variance in the
loss tail from same-day clustering alone. On simulated stocks with correct
forecasts that breach together, a binomial test rejects 31% to 32% of the time
at a nominal 5%. The pooled tests here therefore sum breaches minus expected
(or score differences) over the stocks forecast on each date and test the mean
of that one series of 13,833 date sums, with a Bartlett window of 24 dates and
a moving-block bootstrap as a check. This is the overall test of Akgun,
Pirotte, Urga and Yang (2024), in the spirit of Driscoll and Kraay (1998). On
the same simulation it rejects 5% to 6% of the time. The rule was written down
before the numbers were looked at.

Coverage
--------

Main design, all days, whole sample. Breaches over expected (1.00 is exact),
with the date-as-unit *z* in brackets; \|z\| above 1.96 is a rejection at 5%.

=========================  ============  ============  ============  ============  ============  ============  ============  ============
Model                      0.1% loss     0.5% loss     1% loss       2.5% loss     2.5% gain     1% gain       0.5% gain     0.1% gain
=========================  ============  ============  ============  ============  ============  ============  ============  ============
Phat free, per side        0.99 (-0.1)   1.02 (+0.3)   1.06 (+1.1)   1.06 (+1.7)   1.01 (+0.2)   0.91 (-3.0)   0.85 (-3.6)   0.78 (-2.9)
Phat free, one distance    1.01 (+0.1)   0.93 (-1.1)   0.94 (-1.1)   0.98 (-0.7)   1.09 (+3.8)   0.99 (-0.4)   0.92 (-1.9)   0.78 (-2.8)
AST                        1.24 (+1.7)   1.07 (+0.9)   1.04 (+0.7)   1.02 (+0.6)   0.99 (-0.4)   0.98 (-0.8)   1.00 (-0.0)   1.02 (+0.2)
GPD tails                  1.22 (+1.7)   1.02 (+0.2)   1.00 (-0.0)   1.02 (+0.6)   0.98 (-1.1)   0.96 (-1.2)   0.98 (-0.5)   1.07 (+0.8)
Student-t                  1.24 (+1.8)   1.00 (-0.0)   0.96 (-0.8)   0.94 (-1.8)   1.07 (+3.0)   1.05 (+1.4)   1.04 (+0.8)   0.94 (-0.6)
Normal                     4.53 (+11.1)  1.85 (+8.8)   1.36 (+5.7)   1.00 (-0.0)   1.10 (+4.3)   1.49 (+12.0)  1.99 (+15.4)  4.58 (+16.9)
=========================  ============  ============  ============  ============  ============  ============  ============  ============

**Loss tail.** No model but the normal is rejected at any level. The 1.22 to
1.24 of AST, GPD tails and Student-t at 0.1% loss are not failures on their
own (*z* +1.7 to +1.8), and neither is the 1.06 of the headline model at 1%
and 2.5% loss. What is established is a paired difference: on the same days
Phat free, per side has 50 fewer 0.1% loss breaches than AST (*z* -5.5) and
46 fewer than GPD tails (*z* -6.4). By score the loss tail does not separate
them: no pinball or FZ0 difference between the headline model and AST or GPD
tails reaches \|z\| of 1.96 at any loss level.

**Gain tail.** The headline model is rejected at 1%, 0.5% and 0.1% gain, with
too few breaches (0.91, 0.85, 0.78), and it scores worse there: pinball *z* of
+3.7 and +3.1 against AST at 1% and 0.5% gain, +4.0 and +3.4 against GPD
tails, and +3.7 and +3.8 against the one-distance form; the FZ0 score agrees
at 1% gain (*z* +2.5, +2.9, +3.5). The one-distance form is rejected at 2.5%
gain (too many breaches) and at 0.1% gain (too few), and Student-t at 2.5%
gain. AST and GPD tails are rejected nowhere.

**Whole density.** Log score per forecast, x 1,000, mean over the 17 stocks: AST -1902.50,
Student-t -1902.94, Phat free per side -1903.06, Phat free one distance
-1903.45, normal -1938.46. Per side is behind AST by 0.57 per 1,000 forecasts
(*z* -3.9), ahead of the one-distance form by 0.39 (*z* +3.5), and cannot be
told from Student-t (-0.11, *z* -0.6).

Expected shortfall
------------------

Actual loss on breach days over the forecast ES, pooled over the 17 stocks
(1.00 is exact; above 1 means the shortfall was understated):

=========================  =========  =========  =========  =========  =========  =========  =========  =========
Model                      0.1% loss  0.5% loss  1% loss    2.5% loss  2.5% gain  1% gain    0.5% gain  0.1% gain
=========================  =========  =========  =========  =========  =========  =========  =========  =========
Phat free, per side        1.102      1.013      0.998      0.993      0.977      0.993      0.999      1.081
Phat free, one distance    1.147      1.047      1.025      1.002      0.969      0.977      0.976      1.041
AST                        1.084      1.039      1.026      1.010      1.000      1.011      1.007      1.065
GPD tails                  1.117      1.050      1.029      1.005      1.003      1.020      1.026      1.092
=========================  =========  =========  =========  =========  =========  =========  =========  =========

All four models in the table understate the shortfall at 0.1% loss, by about
8% to 15%. Per
stock, the McNeil–Frey one-sided bootstrap test rejects in 8 of 136
stock-levels for the headline model, 11 for the one-distance form, 17 for
AST, 23 for Student-t, 24 for GPD tails and all 136 for the normal; about 7
are expected by chance. Stocks are correlated, so these counts are
descriptions; there is no date-as-unit test of the ES residuals.

What the results-day adjustment changes
---------------------------------------

Results days are 1.7% of stock days from 2005 (1,592 stock-days). Under a
plain GARCH(1,1) filter they carry most of the far tail. For the headline
model there are 79 breaches at 0.1% loss on those days against 1.6 expected,
and at 0.5% to 2.5% the ratios are 9 to 26 times expected (*z* +12.6 to
+20.4) in both tails. With the results-day rule its ratios on those days are
0.94 to 1.38 at 0.5% to 2.5% (\|z\| at most 1.6), with no 0.1% breach on
either side.

- **Far tail from 2015.** All days, 2015 to 2026, Phat free one distance at
  0.1% loss and gain: 1.61 and 1.77 under plain GARCH (*z* +2.7, +3.5,
  rejected), 1.02 and 1.14 with the rule (*z* +0.1, +0.8).
- **Scores.** The log score of every fat-tailed model rises by about 11 per
  1,000 forecasts (AST from -1913.44 to -1902.50). The spread between the
  fat-tailed models is under 1 under either filter, and their order does not
  change. Knowing the dates is worth more than the choice of innovation model.
- **Fitted shapes.** The median fitted tail shapes from 2005 roughly halve
  (Phat free one distance 0.07 and 0.07 to 0.03 and 0.02; GPD tails 0.14 and
  0.11 to 0.08 and 0.05), and Phat free fits at a shape of zero become more
  common. A fitted shape is not a tail-index estimate, and a fitted shape of
  zero is not evidence of a thin tail: with few tail points the likelihood
  cannot tell a small positive shape from zero (see :doc:`simulation`).
- **Ordinary days.** Without the rule every model is too wide on ordinary days
  and far too narrow on results days, two errors that partly cancel in the
  pooled ratio. With it the ordinary-day error comes into view; no
  results-aware ordinary-day ratio from 2015 is rejected.

Eras
~~~~

Of 96 five-year block ratios (two models, 1% and 2.5% loss, two filters, two
kinds of day), 1 is rejected with the date as the unit (*z* +2.00; bootstrap
*p* 0.06), against 42 by a binomial test. The reading that ordinary days
breach more from 2015 is weaker than the raw ratios suggest: for 2015 to 2026
as a whole, the headline model on ordinary days under the results-aware filter
is rejected at 2.5% loss (1.20, *z* +2.5) and not at 1% loss (1.18, *z* +1.6).
What is established is a change in ordinary-day residual size: mean square 0.891
(*z* -3.1) in 2010 to 2014 and 1.121 (*z* +2.9) in 2020 to 2024. A filter with
no long-run level (fixed decay 0.94, same results-day rule) has fewer loss
breaches in 2020 to 2024 on the same days (43 at 1% loss, *z* +3.6; 79 at
2.5%, *z* +4.5) but more in 2010 to 2014, and scores worse overall (log score
1.6 per 1,000 lower for every fat-tailed model, in 15 of 17 stocks).

What did not hold up
--------------------

These come from earlier designs (plain GARCH filter, 18 series including the
S&P 500). Their pooled ratios were not retested with the date
as the unit, so read them as descriptions.

- **The implied junction.** With a 1,000-day window its VaR is far too wide:
  breached at 29% to 40% of the expected rate by likelihood and 7% to 16% by
  the two-stage fit, rejected in all 18 series at each of the four levels
  tested (1% and 2.5% in each tail). Its log score is no better than the
  normal's.
- **The two-stage fit** (Hill double bootstrap for the tail shapes, then the
  rest by likelihood). With a 1,000-day window the free-junction version
  breaches about 14% too often in the loss tail and its ES is too cautious
  (ratio 0.91 to 0.96). With a 2,500-day window it is far too cautious in the
  gain tail (0.54 of expected breaches at 0.1% gain, rejected in 10 of 18
  series), its ES forecasts are 2% to 10% too large, and it has the worst
  scores. In the simulation study it overstates far quantiles.
- **Short windows.** Moving from 1,000 to 2,500 days helped every model (Phat
  free one distance at 0.1% loss 1.46 to 1.34, AST 1.75 to 1.53, same days),
  and in a calibration run even the true model over-breached the 1% loss level
  by 10% to 16% with 1,000-point windows. With 2,500 points the fitted shape
  was still at zero in 37% (left) and 25% (right) of one-distance refits.
- **All history at equal weight.** Fitting on every past residual did not
  improve coverage, because residual distributions drift. Down-weighting old
  residuals (half-life about 625 to 1,250 days) did, which is why the main
  design uses it; the half-life was chosen after seeing the results.
- **Ordinary days breach more from 2015.** Weaker than first read; see `Eras`_.

Limits
------

- 17 large companies that still exist today (survivorship); dividends not
  included; one-day horizon only.
- Results dates exist only from late 2004. The filing date stands in for the
  announcement date and was not checked filing by filing. One multiplier rule,
  a scale only.
- One lag and one block length, fixed in advance. The test is of the pooled
  mean, so opposite errors in different stocks can cancel. 48 coverage cells,
  not adjusted for multiple tests (about 2 false rejections expected at 5%).
  No date-as-unit test of the ES residuals; per-stock counts are descriptions.

What to take from this
----------------------

- In the loss tail, Phat free, per side is as good as AST and GPD tails by
  every test here, with fewer 0.1% loss breaches on the same days. It is not
  better by score. Over both tails it has the fewest per-stock ES rejections
  on the one-sided test (a description, not a test).
- In the gain tail it is too cautious at 1% and below, and scores worse than
  AST and GPD tails at 1% and 0.5%. Where the gain tail matters, AST and GPD tails did better here.
- On the whole density AST is slightly ahead of the headline model, and
  Student-t cannot be told from it.
- The implied junction should not be used for returns, and the two-stage fit
  is not supported. Fit Phat free by likelihood (:doc:`../notebooks/mle_fit`,
  :doc:`../guide`).
- For single stocks, handling results days in the volatility filter matters
  more than the choice of tail model.
