Fit on daily returns
====================

This page reports how the Phat family fits real return series: the S&P 500 and
17 large US stocks, daily returns. It compares the two forms of Phat (the implied
junction of 1.0.0 and the free junction of 1.1) with five other models. The
headline model for returns is Phat free, per side
(``junction='free', per_side=True``). For how to run these fits yourself, see
:doc:`../guide` and :doc:`../notebooks/mle_fit`; for the wider picture, see
:doc:`index`.

The analysis was done by the package author with ``phat-tails`` 1.1.0. The
analysis scripts are not part of the package; they will be released with a paper
in preparation.

What was fitted
---------------

**Series.** The S&P 500 and 17 large US stocks (AAPL, AMD, BA, CAT, DIS, F, GE,
IBM, INTC, JNJ, JPM, KO, MRK, MSFT, PG, WMT, XOM), the same 18 series as in
:doc:`backtest`.

**Three data sets.**

* *Raw returns*: daily simple returns in percent over the whole history, 10,254
  to 19,346 days per series (267,222 in all).
* *Residuals* (the main data set): standardised residuals from a rolling
  GARCH(1,1) filter, 7,754 to 16,846 days per series (222,222 in all). Each day's
  volatility is forecast from earlier returns only, so the residuals are out of
  sample for the filter. The first 2,500 days of each series, which the filter
  needs to start, are left out. For the 17 stocks the filter multiplies the
  volatility forecast on company results (earnings) days by a ratio set before the
  day, a known device from the literature; the S&P 500 has no results days and
  uses the plain filter.
* *Plain GARCH residuals*: the 17 stocks without the results-day rule, as a check.

**Nine models**, with their number of parameters:

==========================================  ==========
Model                                       Parameters
==========================================  ==========
Normal                                      2
Student-t                                   3
Asymmetric Student-t (AST)                  5
``gng``: normal body, Pareto tails          8
``gngcon``: the same, continuous            6
Phat, implied junction                      4
Phat free, one distance                     5
Phat free, per side (headline)              6
Phat free, per side, two-stage              6
==========================================  ==========

``gng`` and ``gngcon`` are the normal-body models with generalized Pareto tails
from the R package ``evmix``, re-implemented in Python (see Limits). The two-stage
fit takes the tail shapes from the Hill double bootstrap and fits the rest by
likelihood. All other fits are full maximum likelihood.

Unless stated otherwise, numbers below are for the residuals, 18 series.

The implied junction against the data
-------------------------------------

The implied junction is rejected on every series in every data set.

* Its log-likelihood is 353 to 857 points below Phat free per side (median 687).
  The likelihood-ratio statistic is at least 706 on 2 degrees of freedom.
* Its fitted tail quantiles are 33% to 47% too far out at every level (median over
  series), and only 0.17 to 0.33 times the expected number of days fall beyond
  them.
* On the residuals it fits worse than the normal distribution on 15 of 18 series.

The reason is structural. With the junction implied by the tail shape, the junction
sits about 0.37 body scales from the centre (at a shape of zero) and each tail
carries 36% to 41% of the mass, so the tails are fitted to the shoulders of the
distribution. This was first seen on the S&P 500 and Coca-Cola, raw returns and
GARCH residuals, where the likelihood fit put both tail shapes at zero. Letting the
junction be estimated gains 293 to 951 log-likelihood points there for one extra
parameter.

Phat free against the other models
----------------------------------

Phat free fits about as well as Student-t and slightly worse than AST.

=====================================================  ==============  ===============  ===============  ===============
Against Phat free per side (6 parameters)              Student-t (3)   AST (5)          ``gngcon`` (6)   One distance (5)
=====================================================  ==============  ===============  ===============  ===============
Median log-likelihood difference                       +0.6            +6.9             -7.6             -4.3
Range                                                  -11.3 to +10.9  -7.0 to +23.6    -22.4 to +2.1    -13.0 to 0.0
Series where the other model is higher                 9               15               2                0
Series best by AIC (of all nine models)                2               13               0                0
Series best by BIC                                     12              6                0                0
Per-day test: headline better / worse at 5%            1 / 1           0 / 10           8 / 0            (nested)
=====================================================  ==============  ===============  ===============  ===============

* The headline model is best by AIC on 3 series and by BIC on none.
* On raw returns the picture is the same and a little less favourable: AST is
  higher on 18 of 18 series (median +13.4), Student-t on 15 (median +7.2),
  ``gngcon`` on 10.
* Against ``gng`` and ``gngcon`` the headline model is ahead on residuals and level
  on raw returns. Those two models are lower bounds (see Limits).
* These margins are small beside the gap to the normal (median 441 points), but
  against AST they mostly point the same way (AST higher on 15 of 18 series).

**Tail quantiles.** The fitted quantile over the empirical quantile, minus 1,
median over the 18 series. Positive means the fitted quantile is further out.

=======================  =========  =========  =======  =========  =========  =======  =========  =========  =============
Model                    0.1% loss  0.5% loss  1% loss  2.5% loss  2.5% gain  1% gain  0.5% gain  0.1% gain  Mean absolute
=======================  =========  =========  =======  =========  =========  =======  =========  =========  =============
Student-t                -1.4%      +0.5%      +2.2%    +2.6%      -1.5%      +0.2%    +0.3%      +3.1%      3.2%
AST                      +1.4%      +1.5%      +1.0%    +0.3%      +0.2%      +0.8%    +0.2%      +2.7%      2.1%
``gngcon``               -1.2%      +3.1%      +2.8%    +1.1%      +1.5%      +2.2%    +1.2%      -0.8%      2.6%
Phat free, one distance  +1.5%      +3.9%      +2.6%    +1.5%      -2.0%      +0.4%    +2.0%      +7.4%      3.3%
Phat free, per side      +2.6%      +2.5%      +1.0%    -0.6%      -0.3%      +2.2%    +3.7%      +6.7%      2.9%
Two-stage                +17.9%     +4.0%      +0.6%    -1.9%      -2.3%      +1.2%    +6.5%      +26.0%     7.8%
=======================  =========  =========  =======  =========  =========  =======  =========  =========  =============

The fat-tailed models are within a few percent of each other, and AST is closest
overall. The headline model's gain side is too far out from 1% outwards: pooled
over series, 0.92, 0.86 and 0.79 of the expected days fall beyond its 1%, 0.5% and
0.1% gain quantiles. This is the same gain-tail failure seen in :doc:`backtest`.
The empirical 0.1% quantile rests on 8 to 17 observations per series, so that
column is noisy.

Inside the family
-----------------

Per side is preferred to one distance, modestly.

* Likelihood-ratio statistic: median 8.5 on 1 degree of freedom, rejected at 5% on
  13 of 18 series and at 1% on 10 (raw returns: 16 and 11).
* AIC prefers per side (median difference 6.5). BIC is level (median 1.0 in favour
  of one distance).
* The asymmetry is systematic. The left junction is further out than the right on
  16 of 18 series (median 1.31 against 1.13 body scales), and the left shape is the
  larger on 17.
* The tails beyond the junctions hold a median 11% (left) and 15% (right) of the
  mass. On raw returns the junctions sit closer in (0.93 and 0.79 body scales) and
  the tails hold 21% and 26%.

What the fitted shapes are, and are not
---------------------------------------

==========================================================================  ======================  ======================
                                                                            Left                    Right
==========================================================================  ======================  ======================
Phat free per side, median fitted shape (range)                             0.078 (0.000 to 0.156)  0.000 (0.000 to 0.062)
Series with the shape on the zero bound                                     1                       11
Series with the shape within 1.96 sandwich errors of zero, or on the bound  10                      18
AST, 1/ν, median (range)                                                    0.189 (0.157 to 0.220)  0.140 (0.105 to 0.225)
Hill double bootstrap, median                                               0.242                   0.188
``gngcon`` shape, median                                                    0.073                   0.000
==========================================================================  ======================  ======================

.. image:: ../_static/evidence/fit_shapes.png
   :alt: For each of the 18 series, the fitted left and right shapes of Phat free per side lie below the AST tail index and the Hill estimate; the right shape is at or near zero for most series.
   :width: 90%

A fitted shape of zero here is not evidence of a thin tail, and the fitted shape is
not a tail-index estimate. Phat free and ``gngcon`` both start the Pareto tail a
little over one body scale from the centre, so the tail holds 10% to 20% of the
data. Most of those observations are shoulder, not far tail, and the shape is chosen
to fit them.

A check makes this concrete. Samples drawn from each series' AST fit have
power-law tails by construction (index 0.19 left and 0.14 right at the median).
Fitted with Phat free per side (20 samples per series, 360 in all), the right shape
comes out exactly zero in 297 samples and the left in 67; the median fitted shapes
are 0.038 and 0.000. The log-likelihood shortfall against the AST the samples were
drawn from is 0.6 to 6.1 points (median per series), the same size as on the real
residuals (median 6.9). :doc:`simulation` shows the same from the other direction.

What the shape does do is fit in-sample quantiles well (the table above). Nothing
here tests extrapolation beyond the sample.

Standard errors
---------------

* **Away from zero the package's errors are sound.** In a parametric bootstrap
  (300 refits for each of IBM, MRK and JNJ, 13,833 days each) the reported errors
  match the spread of refits: for the IBM left shape, spread 0.046 against a
  reported 0.044. The 95% intervals cover 91% to 97%.
* **Near zero they are not normal errors.** Drawing from a right shape of 0.015,
  103 of 300 refits end on the zero bound; from 0.057, 17 of 300. An estimate on the
  bound has no standard error, and the errors of the other parameters are then
  computed with it held fixed: for JNJ the reported error of the right distance is
  0.042 against a refit spread of 0.063.
* **Sandwich errors** that allow for serial dependence are larger than the
  package's (observed information): by 22% (left shape) and 39% (right shape) at
  the median on residuals, and 43% and 37% on raw returns, where volatility
  clustering makes the independence assumption plainly wrong. On raw returns, use
  sandwich errors.
* The package's default search was never beaten by six extra starting points
  (largest gain 0.00 log-likelihood on all 159 fits).

Out-of-sample checks
--------------------

**70/30 split.** Each model fitted to the first 70% of a series and scored on the
last 30%. This goes against the headline model: Student-t has the higher held-out
log score on 17 of 18 series (significantly on 12), one distance on 14 (11), AST on
13 (8). Every fat-tailed model has too many held-out days beyond its loss quantiles
(1.13 to 1.38 times expected at 0.5% to 2.5% loss). Per side is hit hardest: 1.38
at 1% loss against 1.24 for Student-t and one distance.

**Interleaved years.** Fit on even calendar years and score odd ones, then the
reverse.

========================================  =============  =======  ===============  ===============
Against Phat free per side                Student-t      AST      ``gngcon``       One distance
========================================  =============  =======  ===============  ===============
Series where the other model is higher    12             16       0                5
Headline better / worse at 5%             0 / 5          0 / 9    11 / 0           3 / 0
========================================  =============  =======  ===============  ===============

**Why they differ.** The last 30% of each series starts between 2006 and 2017
(2010 for the ten longest stocks), and the residuals' scale rose from 2015 (see
:doc:`backtest`). The split mostly measures how much the series changed. With
interleaved years that effect goes: per side is ahead of one distance on 13 series,
and Student-t's lead falls from 17 series to 12. AST's lead stays. So per side does
not overfit in the usual sense, but it transfers worse across a change in the series
than a 3-parameter Student-t. The rolling backtest, which refits often with
decaying weights, is the design closest to real use.

The two-stage fit
-----------------

The two-stage fit (Hill shapes first, then the rest by likelihood) is worse than
every likelihood fit except the implied junction.

* It is 10 to 33 log-likelihood points below the full likelihood fit of the same
  model.
* Its 0.1% quantiles are 18% (loss) and 26% (gain) too far out, and 0.53 and 0.35
  times the expected number of days fall beyond them.
* The reason: the Hill shapes (medians 0.24 and 0.19) are applied from junctions
  near 1.6 body scales (medians 1.65 and 1.58), where the likelihood wants a much
  smaller shape.

Limits
------

* ``gng`` and ``gngcon`` are Python re-implementations from the ``evmix``
  reference pages; ``evmix`` itself (R) was not run. The thresholds are searched on
  a restricted grid (tail fraction capped at 30%) with a few starting points, so
  their likelihoods are lower bounds. ``gng`` contains ``gngcon`` as a special case
  yet scores lower on 10 of 18 series, so the grid binds.
* The in-sample per-day test is a Diebold-Mariano statistic on per-day log-density
  differences. It is not checked against Vuong (1989), ignores estimation error and
  does not apply to the nested Phat pairs. Read its counts as descriptive; the
  held-out comparisons do not have this problem.
* The likelihood-ratio tests assume independent observations and a parameter away
  from its bound. Residuals are close to independent in level but not in scale, and
  on 11 series the right shape is on its bound. The implied-junction result (statistics
  of 706 and more) does not depend on this; the one-distance result (median 8.5) is
  nominal.
* The 18 series overlap in time and move together, so "13 of 18" is not 13
  independent confirmations. No pooled test across series was run.
* Simple returns, not log returns. Raw returns of the older stocks contain exact
  zeros (up to 6.3% of days), which no continuous model fits; the residuals contain
  none. The residuals depend on the filter; a different filter gives different
  residuals.
* 17 large surviving companies and one index.
* The AST-draw check uses 20 samples per series and the bootstrap three series.

What to take from this
----------------------

* The implied junction does not fit daily returns or residuals. Use
  ``junction='free'``.
* Phat free fits about as well as Student-t and slightly worse than AST, in sample
  and held out. It does not fit better than either on these data.
* Inside the family, per side is preferred to one distance on most series, with the
  left junction further out than the right.
* In-sample tail quantiles are within a few percent for all fat-tailed models; the
  headline model is too wide in the far gain tail.
* The fitted shape is not a tail-index estimate. A shape of zero does not mean a
  thin tail.
* The package's standard errors are sound away from zero, not near it. Prefer
  sandwich errors on raw returns.
* Do not use the two-stage fit for far quantiles; it overstates them.
