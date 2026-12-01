"""What a trade costs, before and beyond the spread.

Three components, in the order they are knowable:

* **Half the spread** — paid on every rupee traded, and the one cost a
  backtest can quote without an assumption.
* **Commission** — a flat charge per unit of notional.
* **Square-root impact** — ``k * sqrt(participation)``, with participation
  ``traded / ADV``. The square root is why capacity is finite: doubling the
  size does not double the cost, but the cost never stops rising, so the
  marginal cost passes the marginal alpha at a finite size.

The model charges *one-way* cost on traded notional: selling 1% of the book and
buying 1% somewhere else trades 2% of notional and pays the one-way cost twice.
Stage 5's ``score_predictions`` quotes the same number against half the traded
notional, so the two are not directly comparable; this module's figure is the
conservative one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    """Spread, commission and square-root impact.

    Parameters
    ----------
    spread_bps:
        Quoted bid-ask spread; half of it is paid on each side.
    commission_bps:
        Commission per unit of notional traded.
    impact_bps_at_full:
        ``k``: impact in basis points when the trade equals the whole ADV.

    Raises
    ------
    ValueError
        If any component is negative.
    """

    spread_bps: float = 4.0
    commission_bps: float = 2.0
    impact_bps_at_full: float = 40.0

    def __post_init__(self) -> None:
        if float(self.spread_bps) < 0.0:
            raise ValueError("spread_bps must be non-negative")
        if float(self.commission_bps) < 0.0:
            raise ValueError("commission_bps must be non-negative")
        if float(self.impact_bps_at_full) < 0.0:
            raise ValueError("impact_bps_at_full must be non-negative")

    @property
    def linear_bps(self) -> float:
        """Half-spread plus commission: what a tiny trade costs."""
        return 0.5 * float(self.spread_bps) + float(self.commission_bps)

    def impact_bps(self, participation: float) -> float:
        """Square-root impact at a given participation.

        Parameters
        ----------
        participation:
            Traded notional divided by ADV, in ``[0, 1]``.

        Returns
        -------
        float
            ``k * sqrt(participation)``.

        Raises
        ------
        ValueError
            If ``participation`` is outside ``[0, 1]``.
        """
        share = float(participation)
        if not 0.0 <= share <= 1.0:
            raise ValueError("participation must be in [0, 1]")
        return float(self.impact_bps_at_full) * math.sqrt(share)

    def one_way_bps(self, participation: float = 0.0) -> float:
        """Cost of trading one unit of notional, in basis points.

        Parameters
        ----------
        participation:
            Traded notional divided by ADV, in ``[0, 1]``.

        Returns
        -------
        float
            ``linear_bps + impact_bps(participation)``.
        """
        return self.linear_bps + self.impact_bps(participation)

    def describe(self) -> str:
        """One line for a report header."""
        return (
            f"costs: half-spread {0.5 * float(self.spread_bps):.1f} bp + "
            f"commission {float(self.commission_bps):.1f} bp + "
            f"{float(self.impact_bps_at_full):.1f} bp * sqrt(participation) "
            f"({self.linear_bps:.1f} bp linear)"
        )
