# P.H.A.T. - **P**areto **H**ybrids with **A**symmetric **T**ails #

The **Phat** family is a set of two-tailed, fully continuous probability distributions for data with heavy tails on both sides. Each tail has its own generalized Pareto shape.

A Phat distribution is an equal-weight mixture of two hybrid Pareto distributions: the Gaussian and generalized Pareto splice of [Carreau and Bengio (2009)](https://www.researchgate.net/publication/226293435_A_hybrid_Pareto_model_for_asymmetric_fat-tailed_data_The_univariate_case), and its mirror image. Mixing hybrid Pareto components with their reflections to model two heavy tails was proposed by Julie Carreau in her [2007 PhD thesis](https://hdl.handle.net/1866/17889) (§3.2), which also applies such mixtures to S&P 500 returns (§4.5). Each member has a Gaussian centre between two junction points and a generalized Pareto tail beyond each junction, plus a Gaussian remnant of the other component.

The forms differ in how the junctions are placed:

| Form | Junctions | Parameters |
|---|---|---|
| Implied junction (the 1.0.0 form) | each fixed by its tail shape, as in Carreau and Bengio | 4: `mu`, `sigma`, `xi_left`, `xi_right` |
| Phat free, one distance | one distance `s` from the centre for both sides, estimated | 5 |
| Phat free, per side | `s_left` and `s_right`, estimated | 6 |

+ `mu` is the location and `sigma` the scale of the Gaussian centre, shared by the two components. `sigma` is a scale parameter, **not** the standard deviation: with the implied junction and a shape of 0.2 in both tails the standard deviation is about 4.6 `sigma`.
+ `xi_left`, `xi_right` are the shapes of the two generalized Pareto tails; in the model, `1/xi` is the tail index alpha. A shape **fitted** to data is a different matter (see [Fitting](#fitting)).
+ `s_left`, `s_right` are junction distances in units of `sigma`. With a free junction the weight of each Pareto tail follows from the same smoothness conditions, so the density stays continuously differentiable. A junction further out gives a wider Gaussian centre and a tail that starts later and weighs less, with the same shape. The implied junction is the special case in which that weight is 1. The one-tailed hybrid with a free junction is due to [Debbabi, Kratz and El Asmi (2015)](https://doi.org/10.1109/COMNET.2015.7566619).

With the implied junction the centre is narrow: it holds only 18% to 28% of the probability for tail shapes between 0 and 1, so the Pareto tails start well inside the shoulders. No member contains the Gaussian distribution: with both shapes at 0 the tails are exponential.

**Which form for returns.** On daily stock returns the implied junction does not fit; estimating the junction repairs it. Phat free, per side (`junction='free', per_side=True`) is the recommended form for returns: it is preferred to one distance by likelihood-ratio tests on 13 of 18 return series. Even so it fits about as well as a Student-t and slightly worse than an asymmetric Student-t; the [evidence](#what-the-evidence-says) is summarised below.

The **phat-tails** package provides the distributions, methods to fit them to a univariate dataset, and a simulator for ARMA-GARCH forecasts with Phat innovations.

## Documentation ##
[![Documentation Status: latest](https://img.shields.io/readthedocs/phat?logo=read-the-docs)](https://phat.readthedocs.io/en/latest)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24569278.svg)](https://doi.org/10.5281/zenodo.24569278)

## Installation ##

```console
$ pip install phat-tails
```

Version 1.1.0 is not on PyPI yet, so the command above still installs 0.0.11. Until it is, install 1.1.0 from the release tag:

```console
$ pip install "phat-tails @ git+https://github.com/rjskene/phat@v1.1.0"
```

Extras work the same way, for example `"phat-tails[all] @ git+https://github.com/rjskene/phat@v1.1.0"`.

The distribution needs Python 3.11 or later, NumPy and SciPy, and nothing else. Optional extras add the rest:

| Extra | Adds | For |
|---|---|---|
| `phat-tails[speed]` | Numba, tqdm | a faster Hill double bootstrap, with a progress bar |
| `phat-tails[garch]` | `arch`, pandas | building a `Garchcaster` from a fitted `arch` model |
| `phat-tails[fit]` | statsmodels | the alternative `backend='statsmodels'` of `Phat.fit` |
| `phat-tails[plot]` | matplotlib | the plotting helpers |
| `phat-tails[all]` | all of the above | |

## Upgrading from 0.0.x ##

Version 0.0.11 and earlier returned wrong quantiles, random draws, means and variances for `Phat` (the density and CDF were right). These are fixed, so numbers change: see [CHANGELOG.md](CHANGELOG.md) for every change in behaviour. Several arguments were also renamed (`sig` to `sigma`, `xi_l`/`xi_r` to `xi_left`/`xi_right`, `p` to `weights`, and others); the old names still work for one release and warn. `PhatNet`, `PhatLoss` and the rest of the TensorFlow module `phat.learn` are removed; `Phat.fit` with the tail shapes held fixed does the same job without TensorFlow.

## Quickstart ##

```python
import numpy as np
import phat as ph
```

The distribution is the class `Phat`, which follows the conventions of the [continuous distributions in scipy.stats](https://docs.scipy.org/doc/scipy/tutorial/stats/continuous.html#continuous-distributions-in-scipy-stats).

```python
mu, sigma, xi = 0, 1, 1/5
phat_dist = ph.Phat(mu, sigma, xi, xi)
```

Below is the density, with the Gaussian piece between the two junction points and the two generalized Pareto tails marked.

![The Phat density with its Gaussian centre and two generalized Pareto tails](https://raw.githubusercontent.com/rjskene/phat/v1.0.0/imgs/output_9_0.png)

Each tail can have its own shape. Here two Phat distributions share a left shape of 1/2; one has a right shape of 1/2, the other 1/20.

```python
dist1 = ph.Phat(mu, sigma, xi_left=1/2, xi_right=1/2)
dist2 = ph.Phat(mu, sigma, xi_left=1/2, xi_right=1/20)
```

![Two Phat densities with different right tail shapes](https://raw.githubusercontent.com/rjskene/phat/v1.0.0/imgs/output_12_0.png)

`Phat` has the usual methods: `pdf`, `cdf`, `sf`, `ppf`, their logarithms, `rvs`, `mean`, `var`, `std` and expected shortfall. Scalars in give scalars out.

```python
phat_dist = ph.Phat(0, 1, xi_left=1/5, xi_right=1/4)
phat_dist.pdf(10)
```

    np.float64(0.004829940665997996)

```python
phat_dist.cdf([.05,1,-0.1])
```

    array([0.51144212, 0.70624103, 0.47567736])

```python
phat_dist.ppf(np.linspace(0,1,5))
```

    array([       -inf, -1.29990407,  0.00205   ,  1.31123432,         inf])

```python
phat_dist.mean(), phat_dist.std()
```

    (0.07777227859374136, 4.904970449920037)

The scale `sigma` is 1 here; the standard deviation is 4.9.

Random draws are exact (a component is picked, then its CDF is inverted) and reproducible with `random_state`. `std_rvs` returns standardized draws, `(x - mean) / std`.

```python
phat_dist.rvs(5, random_state=42)
```

    array([ 3.50281185,  0.62586189,  5.26354801, -0.01229218, -6.60785272])

## Fitting ##

For returns, fit Phat free with a junction distance for each side:

```python
x = phat_dist.rvs(20_000, random_state=1)

res = ph.Phat.fit(x, junction='free', per_side=True)   # six parameters, by maximum likelihood
res.params, res.bse, res.conf_int()                      # estimates, standard errors, intervals
res.at_bound                                             # estimates on a bound of the search, if any
res.dist                                                 # the fitted Phat
res.dist.s_left, res.dist.s_right                        # junction distances, in units of sigma
```

The other forms are options:

```python
res = ph.Phat.fit(x, junction='free')                  # Phat free, one distance for both sides
res = ph.Phat.fit(x)                                   # implied junction, four parameters
res = ph.Phat.fit(x, xi_left=0.2, xi_right=0.25)       # two-stage: tail shapes held fixed
xi_left, xi_right = ph.two_tailed_hill_double_bootstrap(x)
res = ph.Phat.fit(x, xi_left, xi_right, junction='free', per_side=True)   # two-stage, junctions fitted
```

`Phat.fit` maximises the likelihood with SciPy and reports standard errors from the observed information. The implied junction is the special case of the free one, so the forms are nested and can be compared by likelihood-ratio tests.

Three points on reading a fit:

+ **A fitted tail shape is not a tail-index estimate.** The shape is fitted from the junction outwards, to every observation beyond it, and most of those are shoulder, not far tail. On return residuals the fitted right shape is often exactly zero while other estimators put the right tail well away from zero. A fitted shape of zero is not evidence of a thin tail.
+ **Near zero, standard errors are unreliable.** An estimate on the zero bound gets no standard error and is listed in `res.at_bound`. Away from zero the package's errors match the spread of refits; on raw returns, where volatility clusters, they are too small.
+ **The two-stage fit is kept for comparison, not recommended.** Taking the shapes from the Hill double bootstrap reads them too high for this model and puts the far quantiles too far out, on return series and on samples drawn from the model itself. Estimate the shapes by likelihood.

See the [user guide](https://phat.readthedocs.io/en/latest/guide.html) and the [fitting notebook](https://phat.readthedocs.io/en/latest/notebooks/mle_fit.html) for a worked example on S&P 500 returns.

The package also provides `ph.Garchcaster`, which simulates forecasts from ARMA and GARCH models with Phat innovations.

## What the evidence says ##

The package author compared the forms with other heavy-tailed models on the S&P 500 and 17 large US stocks (daily returns), by in-sample fit, by simulation and by a rolling backtest. Details, tables and limits are in the [evidence pages](https://phat.readthedocs.io/en/latest/evidence/index.html). The analysis scripts are not part of the package; they will be released with a paper in preparation.

What it does well:

+ **Fixing the junction problem.** On GARCH residuals of the 18 series (7,754 to 16,846 days each) the implied junction is 353 to 857 log-likelihood points below Phat free per side, and below the normal on 15 of 18 series. One or two junction distances repair it. ([fit](https://phat.readthedocs.io/en/latest/evidence/fit.html))
+ **A sound estimator on its own data.** In a simulation with 300 samples per design at 1,000, 5,000 and 20,000 points, the likelihood fit recovers all six parameters without bias; the root mean square error of a fitted shape is 0.09 to 0.15, 0.05 to 0.07 and 0.02 to 0.04 at the three sizes with the junctions where the residuals put them (about 12% of the mass in the left tail and 17% in the right). Where the smaller model is true, likelihood-ratio tests inside the family reject 2% to 8% of the time at a nominal 5%. ([simulation](https://phat.readthedocs.io/en/latest/evidence/simulation.html))
+ **Calibrated far loss quantiles.** In a rolling backtest on the 17 stocks (205,376 one-day forecasts, GARCH(1,1) filter with a results-day adjustment), the 0.1% loss quantile of Phat free per side is breached 0.99 times the expected number, against 1.24 for the asymmetric Student-t (AST) and 1.22 for a normal body with generalized Pareto tails. Allowing for stocks breaching on the same days, no heavy-tailed model is rejected in the loss tail (AST's 1.24 included); what is established is the paired difference, 50 fewer breaches than AST at 0.1% loss on the same days. No quantile score separates Phat free per side from AST or the generalized Pareto tails model in the loss tail. ([backtest](https://phat.readthedocs.io/en/latest/evidence/backtest.html))

Where it falls short:

+ **Level with Student-t, slightly behind AST in sample.** Against Phat free per side, AST has the higher log-likelihood on 15 of 18 series (median 6.9 points) and Student-t on 9 (median 0.6). AIC picks AST on 13 series and Phat free per side on 3; BIC picks Student-t on 12 and Phat free per side on none. ([fit](https://phat.readthedocs.io/en/latest/evidence/fit.html))
+ **Too wide in the gain tail.** In the backtest Phat free per side has too few breaches at 1%, 0.5% and 0.1% gain (0.91, 0.85 and 0.78 of expected), and is rejected at all three; AST is rejected nowhere. Its quantile scores at 1% and 0.5% gain are worse than AST's, and over the whole density its log score is 0.57 per 1,000 forecasts behind AST's. ([backtest](https://phat.readthedocs.io/en/latest/evidence/backtest.html))
+ **Shapes are not tail indices.** The fitted right shape is on the zero bound on 11 of 18 series, while AST puts its comparable right tail parameter (1/ν) at about 0.10 to 0.23. On samples drawn from the AST fits to these series, whose tails are power laws by construction, Phat free per side fits a right shape of exactly zero in 297 of 360 samples. In simulation, on samples from the AST fitted to these residuals Phat free understates the 0.01% loss quantile by about 7% (within 1% at 0.1%); on samples from a normal body with Pareto tails it is the t family that falls short. Far quantiles beyond the data carry the model's assumption. ([fit](https://phat.readthedocs.io/en/latest/evidence/fit.html), [simulation](https://phat.readthedocs.io/en/latest/evidence/simulation.html))
+ **The two-stage fit overstates far quantiles.** On the 18 series it is 10 to 33 log-likelihood points below the likelihood fit, with 0.1% quantiles 18% (loss) and 26% (gain) too far out (medians over the series). On samples from the model itself its 0.1% loss quantile is 15% to 25% too far out. ([fit](https://phat.readthedocs.io/en/latest/evidence/fit.html), [simulation](https://phat.readthedocs.io/en/latest/evidence/simulation.html))

For single stocks, the choice of innovation model mattered less than company results days. Those days are 1.7% of stock days and, from 2015 and under a plain GARCH(1,1) filter, hold 58% of the standardised residuals beyond ±4. Scaling the volatility forecast on them, a known device from the literature, raised the log score of every heavy-tailed model by about 11 per 1,000 days; the spread between those models is under 1. ([backtest](https://phat.readthedocs.io/en/latest/evidence/backtest.html))

## Citing ##

Each release is archived on Zenodo under its own DOI. Cite the version you used: the DOI [10.5281/zenodo.24569278](https://doi.org/10.5281/zenodo.24569278) covers all versions, resolves to the latest, and its page lists the DOI of every release (version 1.0.0 is [10.5281/zenodo.24569279](https://doi.org/10.5281/zenodo.24569279)).

Citation metadata is in [CITATION.cff](CITATION.cff); GitHub shows it under "Cite this repository".

## Also Check Out ##

+ [tail-estimation](https://github.com/ivanvoitalov/tail-estimation)
    + built as part of [Ivan Voitalov et al (2019)](https://journals.aps.org/prresearch/pdf/10.1103/PhysRevResearch.1.033034) on tail index estimation techniques for power law phenomenon in scale-free networks
    + `two_tailed_hill_double_bootstrap` is adapted from this package
+ [evmix](https://www.jstatsoft.org/article/view/v084i05), an R package of extreme value mixture models, including the hybrid Pareto and normal models with two generalized Pareto tails
+ [thresholdmodeling](https://github.com/iagolemos1/thresholdmodeling) for a package on manual Peak-over-Threshold (PoT) analysis.

## Contributing and support ##

Bug reports, questions and suggestions are welcome on the [issue tracker](https://github.com/rjskene/phat/issues). To contribute code or documentation, see [CONTRIBUTING.md](https://github.com/rjskene/phat/blob/master/CONTRIBUTING.md).

## Licence ##

MIT. See [LICENSE](LICENSE).
