Simulation: what the likelihood fit recovers
============================================

This page reports a simulation study run by the package author with
``phat-tails`` 1.1.0. It asks two questions: does the likelihood fit of Phat
free recover the parameters when the data really come from Phat, and what does
it report when they come from another family? The analysis scripts are not part
of the package; they will be released with a paper in preparation. The fit to
real return series is on :doc:`fit`, the risk backtest on :doc:`backtest`, and
the fitting options themselves in :doc:`../guide` and :doc:`../notebooks/mle_fit`.

Design
------

All samples are independent draws. Two arms:

* **The model is right.** Samples from Phat free with location 0 and body
  scale 1, in four designs that differ in how much of the sample is in a tail.

  * A: junctions at 1.3 (left) and 1.1 (right) body scales, the medians fitted to
    the backtest residuals; about 12% of the mass in the left tail and 17% in the
    right. Eight pairs of tail shapes: (0.1, 0.1), (0.2, 0.2), (0.33, 0.33),
    (0.5, 0.5), (0.2, 0.05), (0.33, 0.1), (0.08, 0) and (0, 0). The pair
    (0.08, 0) is the median fit to the residuals.
  * B: both junctions at 0.85, as fitted to raw returns; 25% of the mass in each
    tail. Shapes 0.1, 0.2 and 0.33.
  * C: both junctions at 2.0; 2.7% of the mass in each tail. Shapes 0.1, 0.2
    and 0.33.
  * D: the implied junction (0.44 body scales, 40% of the mass in each tail),
    both shapes 0.2.

* **The model is wrong.** Samples from Student-t with 3 degrees of freedom
  (tail index 0.333) and with 6 (0.167); from the asymmetric Student-t (AST)
  with the median parameters fitted to the backtest residuals (tail index 0.189
  left, 0.140 right); and from a normal body with generalized Pareto tails of
  shape 0.2, joined continuously at ±1.5 (6.7% of the mass in each tail).

Sample sizes are 1,000, 5,000 and 20,000; the backtest's residual series have
7,754 to 16,846 days. Each cell and size has 300 replications, so a true
coverage of 95% or a rejection rate of 5% is measured to about ±2.5 points.

Estimators, all by maximum likelihood unless noted:

* Phat free, per side (``junction='free', per_side=True``): every cell.
* Phat free, one distance: designs B, C, D, the A cell (0.2, 0.2), and the
  wrong-model arm.
* The implied junction: design D.
* Two-stage (Hill double bootstrap for the shapes, the rest by likelihood):
  three A cells and the wrong-model arm; 150 replications, 5 bootstrap runs per
  fit rather than the package default.
* Student-t and AST: the wrong-model arm as the yardstick, and two A cells.

Fits use the package defaults (:meth:`Phat.fit <phat.dists.Phat.fit>` with its three built-in
starting points), as a user would run them. Each fit records the estimates, standard
errors, log-likelihood and quantiles at 1%, 0.1% and 0.01% in each tail. The
0.01% quantile lies beyond the data at every sample size except 20,000, where
about two points fall past it.

Recovery on the model's own data
--------------------------------

On Phat samples the per-side likelihood fit recovers all six parameters. In
design A with true shapes 0.1 to 0.5, the mean error of a fitted shape is at
most 0.019 at n = 1,000 and at most 0.004 from n = 5,000. Location and body
scale show no bias, and their intervals cover 91% to 98% in every cell. No fit
failed or was flagged as not converged in 13,500 per-side fits.

The spread of a fitted shape (root mean square error) halves when the sample
quadruples, and depends on how much of the sample is in the tail:

==========================  ============  ============  ============
Design (mass per tail)      n = 1,000     n = 5,000     n = 20,000
==========================  ============  ============  ============
D, implied junction (40%)   0.07          0.03          0.015
B (25%)                     0.08 to 0.11  0.04          0.02
A (12% and 17%)             0.09 to 0.15  0.05 to 0.07  0.02 to 0.04
C (2.7%)                    0.19 to 0.36  0.12 to 0.15  0.06 to 0.07
==========================  ============  ============  ============

The junction distances in design A have a root mean square error of 0.14 to
0.27 at n = 1,000, 0.07 to 0.13 at 5,000 and 0.03 to 0.07 at 20,000. With the
junction far out (design C) and 1,000 points the distance is barely identified
(error 0.5 to 1.1), and a true shape of 0.1 is fitted as exactly zero in 53% to
57% of samples, a true 0.2 in 32% to 45%.

Near zero
---------

The tail shape has a lower bound of zero, and near it the estimate piles up on
the bound.

* With a true shape of 0, the estimate is exactly zero in 44% to 59% of samples
  at every sample size. That is what theory says for a parameter on the edge of
  its range (about half the time), and more data do not remove it.
* With a true shape of 0.1 (design A) it is zero in 21% to 29% of samples at
  n = 1,000, 3% to 4% at 5,000 and never at 20,000. For a true 0.05 the shares
  are 40%, 19% and 2%.
* At a true shape of 0 there is a small upward bias: +0.035 to +0.05 at
  n = 1,000, +0.01 at 20,000.
* The package's interval is too wide near zero. In design A, among the samples
  that get a standard error, with a true shape of at most 0.1 and n at most
  5,000, the interval covers the truth 97% to 100%
  of the time and the reported standard error is 1.1 to 1.8 times the actual
  spread. Away from zero (true shape 0.2 or more, n at least 5,000) coverage is
  90% to 97% and the ratio 0.9 to 1.1.

So a fitted zero says little about a true shape below roughly 0.1 unless the
sample is long. It is a property of the estimator at the edge of its range and
is not evidence that the tail is thin.

Quantiles
---------

Fitted quantiles, per side, across all 15 cells of the first arm. The error is
the fitted quantile over the true one, minus one; median and root mean square
(RMS) error by sample size (1k = 1,000 points):

=======  ============  ===========  ===========  ============  ===========  ==========
Level    Median, 1k    Median, 5k   Median, 20k  RMS, 1k       RMS, 5k      RMS, 20k
=======  ============  ===========  ===========  ============  ===========  ==========
1%       −2% to 0%     −1% to 0%    0%           4% to 15%     2% to 7%     1% to 3%
0.1%     −8% to +2%    −2% to +2%   −1% to +1%   10% to 45%    5% to 17%    2% to 9%
0.01%    −18% to +4%   −6% to +3%   −2% to +2%   21% and up    9% to 40%    4% to 17%
=======  ============  ===========  ===========  ============  ===========  ==========

From 5,000 points the fitted quantiles are unbiased; the far ones are noisy. At
1,000 points the far quantiles are understated in the median (up to 18% at the
0.01% level), and in design C a few samples give wild values (root mean square
error up to 150%, and 670% in one cell). The larger the true shape, the noisier
the far quantile: at n = 5,000 in design A the 0.1% quantile has a root mean
square error of 8% (shape 0.1), 10% (0.2), 13% (0.33) and 17% (0.5).

Likelihood-ratio tests inside the family
----------------------------------------

The tests have the right size. One distance against per side where the two
distances really are equal (designs B, C, D), and the implied junction against
per side where it is true (D): 24 tests of 300 samples each, with rejection at
the 5% level running from 2% to 8%, mean 4.6%.

Power, design A (true distances 1.3 and 1.1): one distance is rejected in 8% of
samples at n = 1,000, 34% at 5,000 and 91% at 20,000. The rejection of one
distance on 13 of the 18 residual series at the 5% level (see :doc:`fit`) is therefore not an artefact of
the test, as far as independent draws can show; the real series are serially
dependent in ways this study does not copy. In 2 of 7,200 pairs (design C,
n = 1,000) the per-side fit ended below the one-distance fit it contains, a
search failure of the default starting points.

One distance or per side
------------------------

When the two distances are equal (B, C), fitting one distance lowers the shape
error by 10% to 25% (for example 0.033 against 0.043 in B at n = 5,000) and the
quantile error by little (0.1% loss quantile 7% to 11% against 8% to 12% at
n = 5,000 in B).

When they differ (A, 1.3 and 1.1), fitting one distance biases both shapes and
the bias does not wear off: left shape −0.06 to −0.07, right +0.04 to +0.05 at
every sample size. At n = 20,000 the interval for the left shape covers the
truth in 20% of samples, and the 0.01% quantiles are 14% too close in (loss)
and 15% too far out (gain). The second distance is cheap insurance, which is
why per side is the recommended form for returns.

The two-stage fit
-----------------

On the model's own data (design A, shapes 0.1, 0.2 and 0.33; 150 samples), the
Hill double bootstrap reads the shape 0.11 to 0.17 too high at every sample
size; for a true 0.2 it gives 0.34, 0.34 and 0.32 at the three sizes. The
likelihood fit on the same samples is within 0.01. The 0.1% loss quantile is
then 15% to 25% too far out and the 0.01% quantile 40% to 60%, and the
log-likelihood is 1 to 2 points lower at n = 1,000 and 13 to 16 lower at
20,000. Under every wrong-model truth the two-stage fit also overstates far
quantiles (figure below). This matches the real series on :doc:`fit`. The
caveat is the 5 bootstrap runs per fit.

When the model is wrong
-----------------------

When the samples come from another family, the fitted shape is not the tail
index. At n = 20,000, Phat free, per side:

=================  =============  =============  ========  =========  ===========  =========
Samples from       True index     Fitted shape   At zero   0.1%       0.01%        Log-lik.
=================  =============  =============  ========  =========  ===========  =========
Student-t(3)       0.333, 0.333   0.155, 0.152   0%, 0%    −6%, −6%   −25%, −26%   −16 / −17
Student-t(6)       0.167, 0.167   0.000, 0.000   53%, 52%  +1%, +2%   −7%, −7%     −4 / −5
AST (real fits)    0.189, 0.140   0.045, 0.000   6%, 94%   +1%, +5%   −7%, 0%      −2 / −8.5
Body plus Pareto   0.200, 0.200   0.209, 0.205   0%, 0%    +2%, +2%   +8%, +7%     +59 / +58
=================  =============  =============  ========  =========  ===========  =========

Pairs are (left, right) or (loss, gain). "Fitted shape" is the median; "At
zero" the share fitted as exactly zero; 0.1% and 0.01% the median quantile
errors; "Log-lik." the mean log-likelihood of Phat free minus Student-t / AST.
"AST (real fits)" uses the median parameters of the real residual fits.

The quantile errors barely move with sample size: they are bias from the wrong
model, not noise. From Student-t and AST samples Phat free
settles on a shape well below the tail index and understates the 0.01% quantile
by up to 26%; inside the range of the data (1% and 0.1%) it is within 6%. From
the body-plus-Pareto samples it is the other way round: Phat free recovers the
shape and the quantiles (within 8%), while Student-t and AST fit a shape of
0.14 and understate the 0.1% quantile by 12% and the 0.01% quantile by 25%.

Run the other way, Student-t and AST fitted to Phat samples (design A, 300
samples per size):

==========  ======  =========  ==========  =============  ===========  ===========
True        n       AST minus  Samples     AST index      AST 0.1%     AST 0.01%
shapes              Phat free  AST higher  (left, right)  error        error
==========  ======  =========  ==========  =============  ===========  ===========
0.08, 0     1,000   −0.3       42%         0.172, 0.152   −6%, −3%     −5%, +4%
0.08, 0     5,000   −2.3       13%         0.177, 0.158   −6%, −1%     −4%, +7%
0.08, 0     20,000  −8.7       1%          0.177, 0.157   −6%, −2%     −4%, +6%
0.2, 0.2    5,000   −7.9       1%          0.247, 0.310   −13%, −5%    −14%, +6%
0.2, 0.2    20,000  −29.8      0%          0.249, 0.308   −11%, −5%    −13%, +5%
==========  ======  =========  ==========  =============  ===========  ===========

"AST minus Phat free" is the mean difference in log-likelihood; the quantile
errors are medians, loss side first. The shape fails as a label in both directions. From Phat samples with shapes
0.08 and 0, AST reports tail indices of about 0.18 and 0.16; from AST samples
with indices 0.19 and 0.14, Phat free reports 0.045 and 0. Fitted shapes cannot
tell the two families apart. The log-likelihood can: if Phat (0.08, 0) were the
truth, AST would trail by about 2 points at 5,000 points and 9 at 20,000; if
the AST were the truth, AST would lead by about 2 and 8.5 at the same two
sizes. On the real
residuals AST leads on 15 of 18 series by a median of 6.9 (:doc:`fit`), the
AST-truth pattern, with the caveat that those series are not independent and
neither family has to be right.

.. image:: ../_static/evidence/simulation_far_quantile.png
   :alt: Median error of the fitted 0.01% loss quantile at n = 20,000 for four
         fits on samples from six distributions; each family is near zero on its
         own data, and the two-stage fit is 22% to 56% too far out throughout.
   :width: 90%

Limits
------

* Independent draws only: no volatility clustering, no results days, and no
  volatility filter fitted in the loop, so the filter's own estimation error is
  not in these numbers.
* Standard errors are the package's (observed information); sandwich errors
  were not simulated.
* 300 replications: coverage and rejection rates are good to about ±2.5 points,
  and root mean square errors at n = 1,000 are moved by single samples.
* The two-stage arm used 5 bootstrap runs and 150 replications.
* Four wrong-model truths; a body-plus-Pareto form with free tail fractions and
  mixtures were not run. Three AST fits of 3,600 failed numerically and are left
  out.

What to take from this
----------------------

* The estimator is sound on its own data: all six parameters are recovered
  without bias, the error falls as it should with sample size, and the
  likelihood-ratio tests inside the family hold their size.
* A tail shape needs a long sample or a junction close in. With 12% to 17% of
  the mass in a tail the shape error is about 0.06 at 5,000 points.
* A fitted shape of zero is uninformative about small true shapes and is not
  evidence of a thin tail. More generally, a fitted shape is a parameter of the
  model, not a tail-index estimate: under a wrong model it can sit far from the
  true index in either direction.
* Phat free recovers quantiles inside the data (1%, 0.1%) well, within 6% in
  the median at n = 20,000 under every truth tried. The 0.01% quantile is an
  extrapolation and carries the model's assumption: Phat free is 7% short under the AST fitted to real residuals and
  25% short under Student-t(3), while the t family is 25% short under a normal
  body with Pareto tails.
* Per side costs little when the distances are equal and avoids a lasting bias
  when they are not.
* The simulation gives no support for the two-stage (Hill-first) fit as a
  default; it overstates far quantiles on the model's own data and on every
  other truth tried.
