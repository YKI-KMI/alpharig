"""Regime labels that could have been computed at the time they are dated.

A regime label is a claim about the state of the market made with data up to
that date. Three rules follow, and each is cheap to break:

* **Filter, never smooth.** A smoothed probability at ``t`` uses ``t+1``. The
  labels here come from a forward pass only.
* **Thresholds need hysteresis.** A state that flips whenever a probability
  crosses 0.5 fifty times a year is not a regime; it is noise with a name. Two
  thresholds (enter and exit) turn a hovering probability into a stable state.
* **Count the episodes before switching hard.** Conditioning a portfolio on a
  regime that has appeared three times, with a rule fitted on those three
  appearances, is fitted noise. Below the configured minimum the system refuses
  hard switching and conditions softly on the probability instead.

The report carries the numbers a reader needs to judge the rule: flip rate,
expected duration, implied switching cost and the episode count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def threshold_regime(
    values: object,
    threshold: float = 0.0,
    window: int | None = None,
    center: bool = False,
) -> pd.Series:
    """Label dates above/below a threshold, optionally on a moving average.

    Parameters
    ----------
    values:
        Series indexed by date.
    threshold:
        Level that separates the two states.
    window:
        Moving-average length applied before thresholding, or ``None`` for the
        raw series.
    center:
        Whether that moving average is centred. ``center=True`` uses future
        observations and is a leak: it exists so the audit has something real
        to reject.

    Returns
    -------
    pd.Series
        Labels of 1.0 (above) and 0.0 (below), missing where the average is
        undefined.

    Raises
    ------
    ValueError
        If ``window`` is not positive.
    """
    series = pd.Series(values, dtype=float).sort_index()
    if window is None:
        smoothed = series
    else:
        if int(window) < 1:
            raise ValueError("window must be positive")
        smoothed = series.rolling(
            int(window), center=bool(center), min_periods=int(window)
        ).mean()
    labels = (smoothed >= float(threshold)).astype(float)
    return labels.where(smoothed.notna())


def hysteresis(
    probability: pd.Series,
    enter: float = 0.6,
    exit: float = 0.4,
) -> pd.Series:
    """Turn a probability into a sticky two-state label.

    The state turns on when the probability reaches ``enter`` and off only when
    it falls to ``exit``, so a probability hovering in between keeps the state
    it had.

    Parameters
    ----------
    probability:
        Probability of the high state, filtered (never smoothed).
    enter:
        Level at which the state turns on.
    exit:
        Level at which it turns off.

    Returns
    -------
    pd.Series
        Labels of 1.0 and 0.0, starting in the low state.

    Raises
    ------
    ValueError
        If the thresholds are not ordered inside ``[0, 1]``.
    """
    if not 0.0 <= float(exit) < float(enter) <= 1.0:
        raise ValueError("hysteresis needs 0 <= exit < enter <= 1")
    values = pd.Series(probability, dtype=float)
    state = 0.0
    out = np.empty(len(values), dtype=float)
    for position, value in enumerate(values.to_numpy(dtype=float)):
        if np.isnan(value):
            out[position] = np.nan
            continue
        if state == 0.0 and value >= float(enter):
            state = 1.0
        elif state == 1.0 and value <= float(exit):
            state = 0.0
        out[position] = state
    return pd.Series(out, index=values.index, name="regime")


def kmeans_regime(
    values: object,
    window: int = 250,
    refit_every: int = 20,
    n_states: int = 2,
    seed: int = 0,
) -> pd.Series:
    """Cluster a state variable using only the data available at each date.

    The clusterer is refitted on a **trailing** window every ``refit_every``
    dates and assigns the current observation, so a label at ``t`` never sees
    ``t+1``. Clusters are ordered by their centre, so state 0 always means the
    lower level.

    Parameters
    ----------
    values:
        Series indexed by date.
    window:
        Trailing observations each fit uses.
    refit_every:
        Dates between refits.
    n_states:
        Number of clusters.
    seed:
        Seed for the clusterer.

    Returns
    -------
    pd.Series
        Labels, missing during the warm-up.

    Raises
    ------
    ValueError
        If the window or refit cadence is not positive, fewer than two states
        are requested, or the series is shorter than one window.
    """
    if int(window) < 2:
        raise ValueError("window must be at least two observations")
    if int(refit_every) < 1:
        raise ValueError("refit_every must be positive")
    if int(n_states) < 2:
        raise ValueError("n_states must be at least two")
    series = pd.Series(values, dtype=float).sort_index()
    if len(series) < int(window):
        raise ValueError(
            f"{len(series)} observations cannot fill a {int(window)}-observation window"
        )

    states = np.full(len(series), np.nan)
    model: KMeans | None = None
    order = np.arange(int(n_states))
    for position in range(int(window) - 1, len(series)):
        if model is None or (position - (int(window) - 1)) % int(refit_every) == 0:
            training = series.iloc[position - int(window) + 1 : position + 1]
            model = KMeans(
                n_clusters=int(n_states), n_init=10, random_state=int(seed)
            ).fit(training.to_numpy(dtype=float).reshape(-1, 1))
            order = np.argsort(model.cluster_centers_.ravel())
        label = model.predict([[series.iloc[position]]])[0]
        states[position] = float(np.where(order == label)[0][0])
    return pd.Series(states, index=series.index, name="regime")


@dataclass(frozen=True)
class RegimeSummary:
    """How often a regime rule changes its mind, and what that costs.

    Attributes
    ----------
    name:
        Label recorded with the summary.
    observations:
        Non-missing labelled dates.
    flips:
        State changes.
    flip_rate:
        Flips per observation.
    expected_duration:
        ``1 / (1 - p_stay)`` with ``p_stay`` estimated from the observed flip
        rate; the mean run length of a state.
    episodes:
        Contiguous runs of the high state: how many *separate* events the rule
        has seen.
    implied_switching_cost_bps:
        Annualised ``flip_rate * periods_per_year * cost per switch``.
    """

    name: str
    observations: int
    flips: int
    flip_rate: float
    expected_duration: float
    episodes: int
    implied_switching_cost_bps: float

    def describe(self) -> str:
        """One line for a report."""
        return (
            f"{self.name}: {self.flips} flips over {self.observations} dates "
            f"({self.flip_rate:.1%}), expected duration "
            f"{self.expected_duration:.1f} dates, {self.episodes} episodes, "
            f"implied switching cost {self.implied_switching_cost_bps:.0f} bp/yr"
        )


def summarise_regime(
    labels: pd.Series,
    name: str = "regime",
    cost_bps_per_switch: float = 10.0,
    periods_per_year: float = 252.0,
) -> RegimeSummary:
    """Measure a regime series: flips, duration, episodes and cost.

    Parameters
    ----------
    labels:
        Two-state labels indexed by date; missing values are ignored.
    name:
        Label recorded with the summary.
    cost_bps_per_switch:
        Round-trip cost of repositioning when the state changes.
    periods_per_year:
        Annualisation factor for the implied cost.

    Returns
    -------
    RegimeSummary
        The measurements.

    Raises
    ------
    ValueError
        If no date is labelled, a label is not 0 or 1, or the cost is negative.
    """
    if cost_bps_per_switch < 0.0:
        raise ValueError("cost_bps_per_switch must be non-negative")
    if periods_per_year <= 0.0:
        raise ValueError("periods_per_year must be positive")
    values = pd.Series(labels, dtype=float).dropna()
    if values.empty:
        raise ValueError("no labelled dates to summarise")
    states = values.round().astype(int).to_numpy()
    if not set(np.unique(states)) <= {0, 1}:
        raise ValueError("regime labels must be 0 or 1")
    n_observations = int(len(states))
    flips = int((states[1:] != states[:-1]).sum())
    flip_rate = flips / max(n_observations - 1, 1)
    duration = float("inf") if flips == 0 else 1.0 / flip_rate
    episodes = int(states[0] == 1) + int(
        ((states[1:] == 1) & (states[:-1] == 0)).sum()
    )
    return RegimeSummary(
        name=str(name),
        observations=n_observations,
        flips=flips,
        flip_rate=float(flip_rate),
        expected_duration=float(duration),
        episodes=episodes,
        implied_switching_cost_bps=float(
            flip_rate * float(periods_per_year) * float(cost_bps_per_switch)
        ),
    )


@dataclass(frozen=True)
class SwitchingDecision:
    """Whether a regime may drive a hard switch, or only soft conditioning.

    Attributes
    ----------
    allowed:
        True for hard switching.
    mode:
        ``"hard"`` or ``"soft"``.
    episodes:
        Independent high-state episodes observed.
    required:
        Minimum configured episodes for hard switching.
    reason:
        The decision as one sentence.
    """

    allowed: bool
    mode: str
    episodes: int
    required: int
    reason: str

    def describe(self) -> str:
        """The decision as one line."""
        return self.reason


def switching_decision(
    summary: RegimeSummary,
    minimum_episodes: int = 8,
) -> SwitchingDecision:
    """Refuse hard regime switching until enough independent episodes exist.

    A rule tuned on three crisis episodes has three observations, whatever the
    sample length. Below the minimum the regime may still be used — softly, as
    a continuous condition — but not as an on/off switch.

    Parameters
    ----------
    summary:
        A measured regime series.
    minimum_episodes:
        Configured floor on independent high-state episodes.

    Returns
    -------
    SwitchingDecision
        The verdict and the sentence behind it.

    Raises
    ------
    ValueError
        If ``minimum_episodes`` is not positive.
    """
    if int(minimum_episodes) < 1:
        raise ValueError("minimum_episodes must be positive")
    allowed = summary.episodes >= int(minimum_episodes)
    if allowed:
        reason = (
            f"hard switching allowed: {summary.episodes} independent episodes "
            f"clears the minimum of {int(minimum_episodes)}"
        )
    else:
        reason = (
            f"hard switching refused: {summary.episodes} independent episodes "
            f"against a minimum of {int(minimum_episodes)}. Condition softly on "
            "the filtered probability instead of switching on a rule fitted to "
            "this few events."
        )
    return SwitchingDecision(
        allowed=bool(allowed),
        mode="hard" if allowed else "soft",
        episodes=int(summary.episodes),
        required=int(minimum_episodes),
        reason=reason,
    )
