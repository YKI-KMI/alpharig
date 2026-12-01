"""A two-state Gaussian hidden Markov model, used as a filter.

The model is the standard one: a Markov chain over two states, each emitting a
Gaussian observation with its own mean and variance. What matters for regimes is
*how* it is applied. The probability attached to date ``t`` here is

    P(state at t | observations up to t)

from a forward pass only. The smoothed probability (using the whole sample) is
sharer and would look better in a report, and it is exactly the leak that makes
a regime study look predictive.

Parameters are estimated by Baum-Welch, i.e. with a backward pass over the data
it is given. That is legitimate only because ``fit`` is meant to receive the
*training window*: the parameters are then frozen and the filter is run forward
across the test period, the same way a scaler is fitted in-fold and applied out
of fold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd

#: Floor on an emission variance, so a degenerate state cannot divide by zero.
VARIANCE_FLOOR = 1e-12


@dataclass
class TwoStateHmm:
    """Two-state Gaussian HMM fitted by EM and applied as a forward filter.

    Attributes
    ----------
    means:
        Emission mean per state.
    variances:
        Emission variance per state; state 0 is always the lower-variance one.
    transition:
        ``transition[i, j] = P(state j at t | state i at t-1)``.
    initial:
        Starting state distribution.
    n_iter:
        Maximum EM iterations.
    tolerance:
        Log-likelihood improvement at which EM stops.
    log_likelihood_:
        Log-likelihood of the fitted model.
    n_iter_:
        Iterations actually run.
    """

    means: np.ndarray | None = None
    variances: np.ndarray | None = None
    transition: np.ndarray | None = None
    initial: np.ndarray | None = None
    n_iter: int = 100
    tolerance: float = 1e-6
    log_likelihood_: float = float("nan")
    n_iter_: int = 0

    # ------------------------------------------------------------------
    # fitting
    # ------------------------------------------------------------------
    def fit(self, values: object) -> Self:
        """Estimate the parameters by Baum-Welch (expectation maximisation).

        Parameters
        ----------
        values:
            One-dimensional observations, e.g. a volatility proxy. Non-finite
            values are dropped.

        Returns
        -------
        Self
            The fitted model, with states ordered by variance.

        Raises
        ------
        ValueError
            If fewer than ten finite observations are supplied.
        """
        observations = np.asarray(values, dtype=float).ravel()
        observations = observations[np.isfinite(observations)]
        if len(observations) < 10:
            raise ValueError("an HMM needs at least ten finite observations")

        means, variances = self._initial_emissions(observations)
        transition = np.array([[0.95, 0.05], [0.05, 0.95]], dtype=float)
        initial = np.array([0.5, 0.5], dtype=float)
        previous = -np.inf

        for iteration in range(1, int(self.n_iter) + 1):
            emissions = _emissions(observations, means, variances)
            alpha, scales = _forward(initial, transition, emissions)
            beta = _backward(transition, emissions, scales)
            gamma = _gamma(alpha, beta)
            xi = _xi(alpha, transition, emissions, beta, scales)

            initial = gamma[0] / max(gamma[0].sum(), 1e-300)
            counted = xi.sum(axis=0)
            totals = counted.sum(axis=1, keepdims=True)
            transition = counted / np.where(totals > 0.0, totals, 1.0)
            weights = gamma.sum(axis=0)
            means = np.where(
                weights > 0.0, (gamma * observations[:, None]).sum(axis=0) / weights, means
            )
            variances = np.maximum(
                np.where(
                    weights > 0.0,
                    (gamma * (observations[:, None] - means) ** 2).sum(axis=0) / weights,
                    variances,
                ),
                VARIANCE_FLOOR,
            )

            likelihood = float(np.log(scales).sum())
            self.n_iter_ = iteration
            if np.isfinite(previous) and abs(likelihood - previous) < self.tolerance:
                break
            previous = likelihood

        order = np.argsort(variances)
        self.means = means[order]
        self.variances = variances[order]
        self.transition = transition[np.ix_(order, order)]
        self.initial = initial[order] / max(initial.sum(), 1e-300)
        self.log_likelihood_ = float(previous)
        return self

    @staticmethod
    def _initial_emissions(observations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Split the sample at its median absolute deviation to start EM."""
        deviations = np.abs(observations - observations.mean())
        cut = float(np.median(deviations))
        low = observations[deviations <= cut]
        high = observations[deviations > cut]
        if len(low) < 2 or len(high) < 2:  # pragma: no cover - degenerate input
            raise ValueError("the observations do not split into two states")
        means = np.array([low.mean(), high.mean()], dtype=float)
        variances = np.array(
            [max(float(low.var()), VARIANCE_FLOOR), max(float(high.var()), VARIANCE_FLOOR)]
        )
        return means, variances

    # ------------------------------------------------------------------
    # filtering
    # ------------------------------------------------------------------
    def filter(self, values: object) -> pd.Series:
        """Filtered probability of the high-variance state.

        Each value uses the observations up to and including its own date and
        the parameters as fitted. Nothing later influences it.

        Parameters
        ----------
        values:
            One-dimensional observations, ideally the series the model was
            fitted on (in sample) or a later window (out of sample).

        Returns
        -------
        pd.Series
            ``P(high state at t | observations up to t)``.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValueError
            If an observation is missing.
        """
        if self.means is None or self.variances is None:
            raise RuntimeError("fit the HMM before filtering with it")
        series = pd.Series(values, dtype=float)
        observations = series.to_numpy(dtype=float)
        if not np.isfinite(observations).all():
            raise ValueError("filtering needs a complete series; fill or trim the gaps")
        assert self.transition is not None and self.initial is not None
        emissions = _emissions(observations, self.means, self.variances)
        alpha, _ = _forward(self.initial, self.transition, emissions)
        return pd.Series(alpha[:, 1], index=series.index, name="probability")

    def describe(self) -> str:
        """One line naming the fitted emission scales and the transition."""
        if self.means is None or self.variances is None:
            return "two-state HMM (unfitted)"
        assert self.transition is not None
        return (
            f"two-state HMM: mu {self.means[0]:+.5f}/{self.means[1]:+.5f}, "
            f"sd {np.sqrt(self.variances[0]):.5f}/{np.sqrt(self.variances[1]):.5f}, "
            f"stay {self.transition[0, 0]:.3f}/{self.transition[1, 1]:.3f}, "
            f"log-likelihood {self.log_likelihood_:.1f}"
        )


def _emissions(
    observations: np.ndarray, means: np.ndarray, variances: np.ndarray
) -> np.ndarray:
    """Gaussian emission density of every observation in every state."""
    out = np.empty((len(observations), len(means)), dtype=float)
    for state in range(len(means)):
        scale = np.sqrt(variances[state])
        out[:, state] = np.exp(
            -0.5 * (observations - means[state]) ** 2 / variances[state]
        ) / (np.sqrt(2.0 * np.pi) * scale)
    out = np.maximum(out, 1e-300)
    return out


def _forward(
    initial: np.ndarray, transition: np.ndarray, emissions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Scaled forward pass: ``alpha[t] = P(state | x_0..x_t)``."""
    n = len(emissions)
    alpha = np.empty_like(emissions)
    scales = np.empty(n, dtype=float)
    current = initial * emissions[0]
    scales[0] = max(current.sum(), 1e-300)
    alpha[0] = current / scales[0]
    for t in range(1, n):
        current = (alpha[t - 1] @ transition) * emissions[t]
        scales[t] = max(current.sum(), 1e-300)
        alpha[t] = current / scales[t]
    return alpha, scales


def _backward(
    transition: np.ndarray, emissions: np.ndarray, scales: np.ndarray
) -> np.ndarray:
    """Scaled backward pass."""
    n = len(emissions)
    beta = np.ones_like(emissions)
    for t in range(n - 2, -1, -1):
        beta[t] = (transition @ (emissions[t + 1] * beta[t + 1])) / scales[t + 1]
    return beta


def _gamma(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Posterior state probabilities, normalised per observation."""
    gamma = alpha * beta
    return gamma / np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)


def _xi(
    alpha: np.ndarray,
    transition: np.ndarray,
    emissions: np.ndarray,
    beta: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    """Expected transition counts, shape ``(n - 1, 2, 2)``."""
    n = len(emissions)
    xi = np.empty((n - 1, transition.shape[0], transition.shape[1]), dtype=float)
    for t in range(n - 1):
        block = (
            alpha[t][:, None]
            * transition
            * (emissions[t + 1] * beta[t + 1])[None, :]
        )
        xi[t] = block / max(block.sum(), 1e-300)
    return xi
