What the evidence says
======================

After releasing 1.1.0, the package author tested the Phat family on daily
returns of the S&P 500 and 17 large US stocks in three ways: a fit comparison
on 18 series, a simulation study, and a rolling value-at-risk and
expected-shortfall backtest. This page summarises the results for anyone
deciding whether to use the package on returns. The detail, with the tables, is
on the three pages listed at the bottom. The analysis scripts are not part of
the package. They will be released with a paper in preparation. Independent
replication is welcome.

Names used here: the implied junction is the 1.0 form, in which each tail
shape also sets where its tail starts. Phat free (``junction='free'``)
estimates the junction distance as well, either one distance for both sides
or one per side (``per_side=True``). Phat free, per side is the form
recommended for returns. :doc:`/guide` says how to fit it and read the result.

Main findings
-------------

.. list-table::
   :header-rows: 1
   :widths: 70 30

   * - Finding
     - Detail
   * - The implied junction does not fit returns. On the GARCH-filtered
       residuals of all 18 series it is 353 to 857 log-likelihood points below Phat free,
       per side, and below the normal distribution on 15 of 18.
     - :doc:`fit`
   * - Phat free fits about as well as Student-t and slightly worse than the
       asymmetric Student-t (AST). AST has the higher log-likelihood on 15 of
       18 series (median 6.9 points), Student-t on 9 (median 0.6). Phat free,
       per side is best by AIC on 3 series and by BIC on none.
     - :doc:`fit`
   * - Per side is preferred to one distance by likelihood-ratio tests on 13
       of 18 series, and held out on 13. On simulated data the test holds its
       size (2% to 8% rejections at a nominal 5%).
     - :doc:`fit`, :doc:`simulation`
   * - The likelihood fit recovers all six parameters on data from the model.
       With the junctions where the real residuals put them and true shapes
       0.1 to 0.5, the root mean square error of a fitted shape is 0.09 to
       0.15 at 1,000 points, 0.05 to 0.07 at 5,000 and 0.02 to 0.04 at 20,000.
     - :doc:`simulation`
   * - A fitted shape is not a tail-index estimate. On the residuals the
       right shape is on the zero bound on 11 of 18 series, where AST puts the
       right tail index at 0.10 to 0.23. On samples drawn from those AST fits
       the right shape is also fitted as exactly zero (297 of 360 samples).
     - :doc:`fit`, :doc:`simulation`
   * - Quantiles inside the data are recovered well. The 0.01% quantile is an
       extrapolation and depends on the family. If the truth is the AST fitted
       to the residuals, Phat free is within 1% at the 0.1% loss quantile and
       7% short at the 0.01% loss quantile.
     - :doc:`simulation`
   * - The two-stage fit (Hill shapes first) overstates far quantiles: on the
       model's own data its 0.1% quantile is 15% to 25% too far out; on the 18
       series it is 10 to 33 log-likelihood points below the likelihood fit.
     - :doc:`fit`, :doc:`simulation`
   * - Backtest, loss tail (17 stocks, 205,376 one-day forecasts): no model
       but the normal is rejected at any level once stocks breaching on the
       same day are allowed for. Phat free, per side has 0.99 of the expected
       breaches at 0.1% loss. No score separates it from AST or GPD tails
       there.
     - :doc:`backtest`
   * - Backtest, gain tail: Phat free, per side is too wide. It has 0.91,
       0.85 and 0.78 of the expected breaches at 1%, 0.5% and 0.1% gain, is
       rejected at all three, and at 1% and 0.5% gain scores worse than AST,
       GPD tails and the one-distance form.
     - :doc:`backtest`
   * - Backtest, log score: AST is ahead of Phat free, per side by 0.57 per
       1,000 forecasts; Student-t cannot be told from it; it is ahead of the
       one-distance form by 0.39.
     - :doc:`backtest`
   * - The largest effect is not the innovation model but company results
       days. Scaling the volatility forecast on those days, a device known from
       the literature, raises the log score of every fat-tailed model by about
       11 per 1,000 days; the spread between those models is under 1.
     - :doc:`backtest`

Where Phat free is strong
-------------------------

- It is a large repair of the 1.0 form: the two junction distances gain 353
  to 857 log-likelihood points on every one of the 18 series.
- Its likelihood fit is sound on its own data, its standard errors are sound
  for shapes away from zero, and the likelihood-ratio tests inside the family
  hold their size.
- In the loss tail of the backtest it is not rejected at any level and is
  level with AST and GPD tails on the quantile scores there.
- If the data really are a normal body with Pareto tails, it reads the far
  quantiles to within 8%, where Student-t and AST are 12% short at the 0.1%
  level and 25% short at the 0.01% level.

Where it is not
---------------

- It does not beat AST on these data, in sample, held out or in the backtest
  log score.
- It is too wide in the gain tail of the backtest at 1% and below.
- Its tail shape cannot be read as a tail index, and a fitted shape of zero
  says nothing about whether a tail is thin.
- Its 0.01% quantile is an extrapolation. If the data are closer to a skewed
  Student-t, it understates that quantile (by 7% under the AST fitted to the
  residuals, by about 25% under a Student-t with 3 degrees of freedom).
- The two-stage fit is not a good alternative to the likelihood fit.

.. toctree::
   :maxdepth: 1

   fit
   simulation
   backtest
