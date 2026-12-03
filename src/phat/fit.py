"""
Maximum-likelihood estimation of the Phat distribution.

:func:`fit_phat` (reached through :meth:`phat.Phat.fit`) maximises the
likelihood with ``scipy.optimize`` and reports standard errors from the inverse
observed information (a finite-difference Hessian at the optimum). It needs
NumPy and SciPy only.

:class:`PhatFit` is the older ``statsmodels`` ``GenericLikelihoodModel``
wrapper, kept for callers who want that results API; it is used when
``Phat.fit(..., backend='statsmodels')`` is requested and needs the ``fit``
extra (``pip install "phat-tails[fit]"``). ``statsmodels`` is imported only on
that path.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.optimize as opt
import scipy.stats as scist

from phat.dists import Phat

__all__ = ['PhatFitResult', 'fit_phat', 'PhatFit']  # noqa: F822  # PhatFit via __getattr__

PARAM_NAMES = ('mu', 'sigma', 'xi_left', 'xi_right')
JUNCTION_NAMES = ('s_left', 's_right')
JUNCTIONS = ('implied', 'free')
_XI_MAX = 10.0
_S_MIN, _S_MAX = 0.05, 5.0
_S_STARTS = (0.6, 1.0, 1.6)
_BOUND_TOL = 1e-8


@dataclass
class PhatFitResult:
    """
    Result of a maximum-likelihood fit of :class:`~phat.Phat`.

    Attributes
    ----------
    params:     estimates of the free parameters, in :attr:`names` order
    names:      names of the free parameters: ``mu``, ``sigma``; unless fixed, ``xi_left``,
                ``xi_right``; and for an estimated junction ``s`` (one distance for
                both sides) or ``s_left``, ``s_right`` (``per_side=True``)
    bse:        standard errors (square roots of the diagonal of :attr:`cov`); ``nan``
                for an estimate that sits on a bound (see :attr:`at_bound`) and where
                the observed information is not invertible
    cov:        inverse observed-information matrix of the estimates that are not on a
                bound; ``nan`` in the rows and columns of those that are
    llf:        log-likelihood at the optimum
    nobs:       number of observations
    fixed:      parameters held fixed during the fit (``xi_left``, ``xi_right``, ``weights``,
                ``s_left``, ``s_right``)
    junction:   ``'implied'`` (junctions follow from the tail shapes, or were given)
                or ``'free'`` (junction estimated)
    per_side:   for ``junction='free'``: ``False`` when one distance was estimated
                for both sides, ``True`` when each side has its own
    converged:  whether the optimiser reported success
    message:    the optimiser's message
    at_bound:   names of the estimates that sit on a bound of the search, typically a
                tail shape at ``xi = 0``. The usual standard errors and Wald intervals
                do not apply to them, so none are reported. A shape on the zero
                bound is not evidence of a thin tail; see the notes of
                :func:`fit_phat`.
    """

    params: np.ndarray
    names: tuple[str, ...]
    bse: np.ndarray
    cov: np.ndarray
    llf: float
    nobs: int
    fixed: dict[str, Any] = field(default_factory=dict)
    converged: bool = True
    message: str = ''
    at_bound: tuple[str, ...] = ()
    junction: str = 'implied'
    per_side: bool = False

    @property
    def params_dict(self) -> dict[str, float]:
        """``{name: estimate}`` for the free parameters."""
        return {name: float(v) for name, v in zip(self.names, self.params)}

    @property
    def all_params(self) -> dict[str, float]:
        """
        ``mu, sigma, xi_left, xi_right`` with fixed values filled in, followed by
        ``s_left, s_right`` when the junctions were estimated or given (they are
        absent for the implied junction).
        """
        out = dict(self.params_dict)
        for name in PARAM_NAMES[2:] + JUNCTION_NAMES:
            if name in self.fixed:
                out[name] = float(self.fixed[name])
        if 's' in out:
            out['s_left'] = out['s_right'] = out.pop('s')
        return {name: out[name] for name in PARAM_NAMES + JUNCTION_NAMES if name in out}

    @property
    def dist(self) -> Phat:
        """The fitted distribution."""
        return Phat(**self.all_params, weights=self.fixed.get('weights'))

    @property
    def aic(self) -> float:
        return 2 * len(self.params) - 2 * self.llf

    @property
    def bic(self) -> float:
        return len(self.params) * np.log(self.nobs) - 2 * self.llf

    def conf_int(self, alpha: float = 0.05) -> np.ndarray:
        """Wald confidence intervals, one row per free parameter."""
        z = scist.norm.ppf(1 - alpha / 2)
        return np.column_stack([self.params - z * self.bse, self.params + z * self.bse])

    def summary(self) -> str:
        lines = [f'Phat maximum-likelihood fit  (nobs = {self.nobs}, llf = {self.llf:.4f})']
        lines.append(f'{"":8} {"estimate":>12} {"std err":>12}')
        for name, est, se in zip(self.names, self.params, self.bse):
            err = '(at bound)' if name in self.at_bound else f'{se:.6f}'
            lines.append(f'{name:8} {est:12.6f} {err:>12}')
        for name, value in self.fixed.items():
            shown = f'{value:.6f}' if isinstance(value, float) else str(value)
            lines.append(f'{name:8} {shown:>12} {"(fixed)":>12}')
        if not self.converged:
            lines.append(f'WARNING: optimiser did not converge: {self.message}')
        return '\n'.join(lines)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.summary()


def _unit_iqr(xi_left: float, xi_right: float, s: float, weights: Sequence[float] | None) -> float:
    """Interquartile range of ``Phat(0, 1, xi_left, xi_right)`` with both junctions at distance ``s``."""
    dist = Phat(0.0, 1.0, xi_left, xi_right, weights=weights, s_left=s, s_right=s)
    q1, q3 = dist.ppf(np.array([0.25, 0.75]))
    return float(q3 - q1)


def _start_values(x: np.ndarray, free_tails: bool) -> np.ndarray:
    """
    Robust starting point: the median for ``mu``; the interquartile range for
    ``sigma`` (for ``xi`` around 0.2 the Phat IQR is about ``2.6 sigma``); ``0.2``
    for a free tail shape.
    """
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    sig0 = max((q3 - q1) / 2.6, 1e-6 * (abs(med) + 1))
    start = [med, sig0]
    if free_tails:
        start += [0.2, 0.2]
    return np.array(start, dtype=float)


def _numerical_hessian(f: Callable[[np.ndarray], float], theta: np.ndarray) -> np.ndarray:
    """Central-difference Hessian of a scalar function. Entries are ``nan`` where ``f`` is not finite."""
    k = theta.size
    h = 1e-4 * np.maximum(1.0, np.abs(theta))
    H = np.empty((k, k))
    f0 = f(theta)
    for i in range(k):
        ei = np.zeros(k)
        ei[i] = h[i]
        H[i, i] = (f(theta + ei) - 2 * f0 + f(theta - ei)) / h[i] ** 2
        for j in range(i + 1, k):
            ej = np.zeros(k)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (
                f(theta + ei + ej) - f(theta + ei - ej) - f(theta - ei + ej) + f(theta - ei - ej)
            ) / (4 * h[i] * h[j])
    return H


def fit_phat(
    values: Iterable[float],
    xi_left: float | None = None,
    xi_right: float | None = None,
    weights: Sequence[float] | None = None,
    start: Sequence[float] | None = None,
    *,
    junction: str = 'implied',
    per_side: bool = False,
    s_left: float | None = None,
    s_right: float | None = None,
    **minimize_kwargs: Any,
) -> PhatFitResult:
    """
    Maximum-likelihood fit of :class:`~phat.Phat` with ``scipy.optimize.minimize``.

    Parameters
    ----------
    values:     observations
    xi_left, xi_right: tail shapes to hold fixed. Give both for the two-stage estimator
                (shapes from the Hill double bootstrap, then the rest by likelihood);
                give neither to estimate them. The two-stage estimator is kept for
                comparison and is not the better one; see the notes.
    weights:    mixture weights to hold fixed (default ``(0.5, 0.5)``)
    start:      starting values for the free parameters, in the order of
                :attr:`PhatFitResult.names`; see :func:`_start_values`. With an
                estimated junction and no ``start``, the search is run from
                several starting junction distances and the best optimum is kept.
    junction:   how the junctions between the Gaussian body and the two tails are set.

                * ``'implied'`` (default): by the tail shapes, as in 1.0.
                * ``'free'``: the junction distance (in units of ``sigma`` from
                  ``mu``) is estimated with the other parameters; see ``per_side``.
    per_side:   with ``junction='free'``, ``False`` (default) estimates one distance
                ``s`` for both sides and ``True`` one per side, ``s_left`` and
                ``s_right``.
    s_left, s_right: junction distances to hold fixed (give both, with
                ``junction='implied'``).
    **minimize_kwargs:  forwarded to ``scipy.optimize.minimize`` (default method
                ``L-BFGS-B`` with ``sigma > 0``, ``0 <= xi <= 10`` and
                ``0.05 <= s <= 5``)

    Notes
    -----
    The implied junction is the special case ``lam = 1`` of the free one, so the
    two fits are nested and twice the difference of their log-likelihoods can be
    referred to a chi-squared distribution (two degrees of freedom with
    ``per_side=True``; a single distance nests the implied junction only when
    the two tail shapes are equal). As a junction moves far out its tail holds few
    observations and the tail shape on that side becomes poorly determined. An
    estimate of ``s`` on its upper bound leaves almost no observations to the
    Pareto piece on that side; it is not evidence about how heavy that tail is.

    **Reading the result.** The points below are set out, with the numbers
    behind them, in :doc:`/guide` and :doc:`/evidence/simulation`.

    * A fitted tail shape is not a tail-index estimate unless the data come
      from this family. The shape is fitted from the junction outwards, to
      every observation beyond it, and most of those are shoulder, not far
      tail. On samples from Student-t and asymmetric Student-t distributions
      the fitted shape is well below the tail index, and for a true index near
      0.17 it is exactly zero in more than half of the samples. A fitted shape
      of zero is therefore not evidence of a thin tail.
    * An estimate on a bound of the search (in practice a shape at zero) gets
      no standard error. It is named in :attr:`PhatFitResult.at_bound`, and the
      standard errors of the other parameters are computed with it held there.
      A true shape of zero is fitted as exactly zero in about half of all
      samples at any sample size.
    * The standard errors come from the observed information and assume
      independent draws from the model. On simulated data they are sound for a
      shape well away from zero and too wide for a shape near zero. Serial
      dependence, as in raw returns, makes them too small.
    * The two-stage estimator (``xi_left`` and ``xi_right`` from the Hill
      double bootstrap) reads the shapes too high for this model and puts the
      far quantiles too far out, both on the daily return series examined in
      :doc:`/evidence/fit` and on samples drawn from the model itself.
      Estimating the shapes by likelihood, as this function does when they are
      not given, is the better fit.

    .. versionadded:: 1.1
       ``junction``, ``per_side``, ``s_left`` and ``s_right``.
    """
    x = np.asarray(values, dtype=float).ravel()
    if x.size < 3:
        raise ValueError('need at least three observations')
    if (xi_left is None) != (xi_right is None):
        raise ValueError('fix both tail shapes or neither')
    if junction not in JUNCTIONS:
        raise ValueError(f'`junction` must be one of {JUNCTIONS}, not {junction!r}')
    if per_side and junction != 'free':
        raise ValueError("`per_side` applies to `junction='free'` only")
    if (s_left is None) != (s_right is None):
        raise ValueError('fix both junction distances or neither')
    given_s = s_left is not None
    if given_s and junction != 'implied':
        raise ValueError("`s_left` and `s_right` fix the junctions; do not combine them with `junction`")
    free_tails = xi_left is None
    n_tail = 2 if free_tails else 0
    n_s = 0 if junction == 'implied' else (2 if per_side else 1)

    def unpack(theta: np.ndarray) -> Phat:
        if free_tails:
            xl, xr = theta[2], theta[3]
        else:
            assert xi_left is not None and xi_right is not None
            xl, xr = float(xi_left), float(xi_right)
        if n_s == 2:
            sl, sr = theta[2 + n_tail], theta[3 + n_tail]
        elif n_s == 1:
            sl = sr = theta[2 + n_tail]
        else:
            sl, sr = s_left, s_right
        return Phat(theta[0], theta[1], xl, xr, weights=weights, s_left=sl, s_right=sr)

    def nll(theta: np.ndarray) -> float:
        try:
            value = float(np.sum(unpack(theta).nll(x)))
        except ValueError:
            return np.inf
        return value if np.isfinite(value) else np.inf

    bounds = [(None, None), (1e-12, None)] + [(0.0, _XI_MAX)] * n_tail + [(_S_MIN, _S_MAX)] * n_s
    kwargs: dict[str, Any] = {'method': 'L-BFGS-B', 'bounds': bounds}
    kwargs.update(minimize_kwargs)

    if start is not None:
        starts = [np.asarray(start, dtype=float)]
    elif n_s == 0:
        starts = [_start_values(x, free_tails)]
    else:
        # A fitted junction changes how much of the spread the Gaussian scale has to
        # carry, so each starting distance gets the scale that matches the data's IQR.
        q1, med, q3 = np.percentile(x, [25, 50, 75])
        xl0, xr0 = (0.2, 0.2) if free_tails else (float(xi_left), float(xi_right))  # type: ignore[arg-type]
        starts = []
        for s0 in _S_STARTS:
            sig0 = max((q3 - q1) / _unit_iqr(xl0, xr0, s0, weights), 1e-6 * (abs(med) + 1))
            starts.append(np.array([med, sig0] + [xl0, xr0][:n_tail] + [s0] * n_s, dtype=float))
    res = min((opt.minimize(nll, theta0, **kwargs) for theta0 in starts), key=lambda r: r.fun)

    theta = np.asarray(res.x, dtype=float)
    names = PARAM_NAMES[:2 + n_tail] + {0: (), 1: ('s',), 2: JUNCTION_NAMES}[n_s]

    # An estimate on a bound has no Wald standard error. The observed information
    # is taken over the remaining parameters, with the bound ones held there.
    on_bound = np.array([
        (lo is not None and value <= lo + _BOUND_TOL) or (hi is not None and value >= hi - _BOUND_TOL)
        for value, (lo, hi) in zip(theta, kwargs.get('bounds') or [(None, None)] * theta.size)
    ])
    inside = np.flatnonzero(~on_bound)

    def nll_inside(sub: np.ndarray) -> float:
        full = theta.copy()
        full[inside] = sub
        return nll(full)

    cov = np.full((theta.size, theta.size), np.nan)
    if inside.size:
        H = _numerical_hessian(nll_inside, theta[inside])
        if np.all(np.isfinite(H)):
            try:
                cov[np.ix_(inside, inside)] = np.linalg.inv(H)
            except np.linalg.LinAlgError:
                pass
    with np.errstate(invalid='ignore'):
        bse = np.sqrt(np.where(np.diag(cov) > 0, np.diag(cov), np.nan))

    fixed: dict[str, Any] = {}
    if not free_tails:
        fixed['xi_left'], fixed['xi_right'] = float(xi_left), float(xi_right)  # type: ignore[arg-type]
    if given_s:
        fixed['s_left'], fixed['s_right'] = float(s_left), float(s_right)  # type: ignore[arg-type]
    if weights is not None:
        fixed['weights'] = tuple(float(v) for v in weights)
    return PhatFitResult(
        params=theta, names=names, bse=bse, cov=cov, llf=-float(res.fun), nobs=int(x.size),
        fixed=fixed, converged=bool(res.success), message=str(res.message),
        at_bound=tuple(name for name, hit in zip(names, on_bound) if hit),
        junction=junction, per_side=bool(per_side),
    )


def __getattr__(name: str) -> Any:
    if name == 'PhatFit':
        return _statsmodels_phatfit()
    raise AttributeError(f"module 'phat.fit' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {'PhatFit'})


_PHATFIT_CACHE: list = []


def _statsmodels_phatfit() -> type:
    """Build (once) the ``statsmodels`` ``GenericLikelihoodModel`` subclass."""
    if _PHATFIT_CACHE:
        return _PHATFIT_CACHE[0]
    try:
        from statsmodels.base.model import GenericLikelihoodModel
    except ImportError as exc:
        raise ImportError('PhatFit requires statsmodels: pip install "phat-tails[fit]"') from exc

    class PhatFit(GenericLikelihoodModel):  # type: ignore[misc]
        """
        ``statsmodels`` ``GenericLikelihoodModel`` for the Phat distribution.

        Parameters
        -----------
        endog:      iterable of observations
        exog:       a constant column (the model has no covariates)
        xi_left:    shape of the left tail. ``None`` to estimate it.
        xi_right:   shape of the right tail. ``None`` to estimate it.
        tail_est:   callable returning ``(xi_left, xi_right)`` from ``endog``; used
                    when both shapes are ``None``.
        """

        def __init__(self,
            endog: Iterable,
            exog: Iterable,
            xi_left: float | None = None,
            xi_right: float | None = None,
            tail_est: Callable | None = None,
            **kwds: Any):
            if xi_right is None and xi_left is None and tail_est is not None:
                self.xi_left, self.xi_right = tail_est(endog)
            else:
                self.xi_left, self.xi_right = xi_left, xi_right

            super().__init__(endog, exog, **kwds)

        def nloglikeobs(self, params):
            """Negative log-likelihood per observation. Infeasible parameters score ``inf``."""
            try:
                if len(params) == 4:
                    phatdist = Phat(*params)
                else:
                    phatdist = Phat(params[0], params[1], self.xi_left, self.xi_right)
            except ValueError:
                return np.full(np.shape(self.endog), np.inf)
            return phatdist.nll(self.endog)

        def fit(self, start_params=None, maxiter=10000, maxfun=5000, **kwds):
            """Start values: see :func:`phat.fit._start_values`."""
            free_tails = self.xi_left is None and self.xi_right is None
            if start_params is None:
                start_params = _start_values(np.asarray(self.endog, dtype=float), free_tails)

            names = ['mu', 'sigma'] + (['xi_left', 'xi_right'] if free_tails else [])
            self.data.xnames = names
            self.k_extra = len(names) - self.exog.shape[1]
            self.df_model = float(len(names) - self.k_constant - self.k_extra)
            self.df_resid = float(np.shape(self.endog)[0] - len(names))

            return super().fit(start_params=start_params, maxiter=maxiter, maxfun=maxfun, **kwds)

    _PHATFIT_CACHE.append(PhatFit)
    return PhatFit
