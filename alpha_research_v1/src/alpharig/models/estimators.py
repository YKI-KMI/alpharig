"""Models that can only be fitted inside a fold.

Stage 5 asks one question of every candidate: does it beat the linear baseline
by more than the noise in the difference? That question is only meaningful if
both models saw exactly the same rows, fitted on exactly the same dates. So
every model here inherits :class:`FoldSafeModel`, whose ``fit`` refuses a design
that reaches outside the fold's training dates — the assertion the feature
engine makes for transforms, applied to the rows a regression consumes.

Two candidates, deliberately far apart in flexibility:

* :class:`RidgeBaseline` — the bar. If a model cannot clear it, the extra
  machinery has to justify itself on evidence, not on plausibility.
* :class:`GbmModel` — shallow and heavily regularised, so its advantage on a
  genuine interaction is not bought with variance.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Self

import lightgbm as lgb
import numpy as np
import pandas as pd

from alpharig.features.fold import FoldGuard, FoldViolationError
from alpharig.features.transforms import NotFittedError


class FoldSafeModel(ABC):
    """Base class for pooled cross-sectional models.

    Parameters are learned from the ``(X, y)`` rows handed to ``fit``, and
    ``fit`` requires the fold those rows come from. ``fitted_`` and
    ``fold_id_`` are the provenance an audit reads, exactly as for a transform.

    Notes
    -----
    ``X`` is the long design produced by
    :func:`alpharig.models.design.stack_panels`: one row per ``(date, name)``,
    one column per feature. Rows whose target is missing are dropped before
    fitting; rows with a missing *feature* are left for the model to handle, so
    a name that is thinly covered is not silently deleted from the sample.
    """

    #: Short name recorded in reports and on the fitted object.
    name: str = "model"

    def __init__(self) -> None:
        self.fitted_: bool = False
        self.fold_id_: int | None = None
        self.n_features_in_: int = 0
        self.n_rows_in_: int = 0

    # -- subclass hooks -------------------------------------------------
    @abstractmethod
    def _fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """Learn parameters from cleaned training arrays."""

    @abstractmethod
    def _predict(self, x: np.ndarray) -> np.ndarray:
        """Score rows with the learned parameters."""

    # -- public API -----------------------------------------------------
    def fit(self, X: pd.DataFrame, y: pd.Series, fold: FoldGuard | None) -> Self:
        """Fit on rows drawn from one training window.

        Parameters
        ----------
        X:
            Long design indexed by ``(date, name)``.
        y:
            Target on the same index. Missing targets are dropped.
        fold:
            The split the rows come from. ``None`` is refused: a model that has
            never seen a fold cannot be shown to have been trained honestly.

        Returns
        -------
        Self
            The fitted model.

        Raises
        ------
        FoldViolationError
            If ``fold`` is ``None`` or ``X`` contains a date outside the fold's
            training window.
        ValueError
            If ``X`` is not ``(date, name)`` indexed, ``y`` is misaligned, or
            fewer than two labelled rows remain.
        """
        if fold is None:
            raise FoldViolationError(
                f"{self.name}.fit requires a FoldGuard. Fitting without a fold is "
                "exactly the leak the harness exists to prevent."
            )
        if not isinstance(X.index, pd.MultiIndex):
            raise ValueError("X must be indexed by (date, name)")
        fold.assert_train_frame(X.index.get_level_values(0), what=f"{self.name}.fit")
        if not y.index.equals(X.index):
            raise ValueError("y must share the design index exactly")
        mask = y.notna().to_numpy()
        if int(mask.sum()) < 2:
            raise ValueError(
                f"{self.name} needs at least two labelled rows, got {int(mask.sum())}"
            )
        self._fit(
            X.to_numpy(dtype=float)[mask], y.to_numpy(dtype=float)[mask]
        )
        self.fitted_ = True
        self.fold_id_ = fold.fold_id
        self.n_features_in_ = int(X.shape[1])
        self.n_rows_in_ = int(mask.sum())
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Score rows, training or test alike.

        Parameters
        ----------
        X:
            Long design with the same feature columns, in the same order, as
            the frame the model was fitted on.

        Returns
        -------
        pd.Series
            One prediction per row, named after the model.

        Raises
        ------
        NotFittedError
            If ``predict`` is called before ``fit``.
        ValueError
            If the feature count differs from the fitted design.
        """
        if not self.fitted_:
            raise NotFittedError(f"{self.name} must be fitted before predict()")
        if int(X.shape[1]) != self.n_features_in_:
            raise ValueError(
                f"{self.name} was fitted on {self.n_features_in_} features but "
                f"received {int(X.shape[1])}"
            )
        return pd.Series(
            self._predict(X.to_numpy(dtype=float)), index=X.index, name=self.name
        )

    def provenance(self) -> dict[str, Any]:
        """What the model learned and where, for run provenance."""
        return {
            "model": self.name,
            "fold_id": self.fold_id_,
            "n_features": self.n_features_in_,
            "n_rows": self.n_rows_in_,
        }


class RidgeBaseline(FoldSafeModel):
    """Cross-sectional ridge regression on pooled rows.

    Features are mean-imputed and standardised with statistics from the
    training rows, and the intercept is left unpenalised, so ``alpha`` shrinks
    the slopes towards zero without pulling the average return towards zero.

    Parameters
    ----------
    alpha:
        L2 penalty. Must be positive; zero would make the baseline an ordinary
        least-squares fit on a collinear design.
    """

    name = "ridge"

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        if alpha <= 0.0:
            raise ValueError("alpha must be positive")
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def _fit(self, x: np.ndarray, y: np.ndarray) -> None:
        # pandas' mean returns NaN (without a warning) for an all-missing column.
        mean = pd.DataFrame(x).mean(axis=0).to_numpy(dtype=float)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        filled = np.where(np.isnan(x), mean, x)
        centered = filled - mean
        scale = centered.std(axis=0)
        scale = np.where(scale > 0.0, scale, 1.0)
        design = centered / scale
        intercept = float(y.mean())
        gram = design.T @ design + self.alpha * np.eye(design.shape[1])
        self.coef_ = np.linalg.solve(gram, design.T @ (y - intercept))
        self.intercept_ = intercept
        self.mean_ = mean
        self.scale_ = scale

    def _predict(self, x: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None and self.mean_ is not None
        assert self.scale_ is not None
        filled = np.where(np.isnan(x), self.mean_, x)
        return ((filled - self.mean_) / self.scale_) @ self.coef_ + self.intercept_

    def provenance(self) -> dict[str, Any]:
        """Ridge coefficients and the fold they came from."""
        base = super().provenance()
        base["alpha"] = self.alpha
        base["coefficients"] = (
            None if self.coef_ is None else [float(v) for v in self.coef_]
        )
        return base


class GbmModel(FoldSafeModel):
    """Shallow, strongly regularised gradient boosting on the same rows.

    The defaults are chosen to make the model *fail* on linear data: depth 3
    with at most 7 leaves, a high minimum leaf size, row and column subsampling
    and a sizeable L2 penalty. A tree ensemble that needs 200 trees to
    reproduce a straight line has already told you it is fitting noise.

    Parameters
    ----------
    n_estimators:
        Boosting rounds.
    num_leaves, max_depth:
        Tree shape.
    learning_rate:
        Shrinkage per round.
    min_child_samples:
        Minimum rows per leaf; the main defence against memorising names.
    subsample, colsample_bytree:
        Row and feature fractions drawn per tree.
    reg_lambda:
        L2 penalty on leaf values.
    seed:
        Seed for every stochastic step, so a result is reproducible.
    """

    name = "gbm"

    def __init__(
        self,
        n_estimators: int = 150,
        num_leaves: int = 7,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        min_child_samples: int = 50,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 5.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if int(n_estimators) < 1:
            raise ValueError("n_estimators must be at least one")
        if int(num_leaves) < 2 or int(max_depth) < 1:
            raise ValueError("a tree needs at least two leaves and depth one")
        if not 0.0 < float(learning_rate) <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if int(min_child_samples) < 1:
            raise ValueError("min_child_samples must be at least one")
        if not 0.0 < float(subsample) <= 1.0:
            raise ValueError("subsample must be in (0, 1]")
        if not 0.0 < float(colsample_bytree) <= 1.0:
            raise ValueError("colsample_bytree must be in (0, 1]")
        if float(reg_lambda) < 0.0:
            raise ValueError("reg_lambda must be non-negative")
        self.params: dict[str, Any] = {
            "n_estimators": int(n_estimators),
            "num_leaves": int(num_leaves),
            "max_depth": int(max_depth),
            "learning_rate": float(learning_rate),
            "min_child_samples": int(min_child_samples),
            "subsample": float(subsample),
            "subsample_freq": 1,
            "colsample_bytree": float(colsample_bytree),
            "reg_lambda": float(reg_lambda),
            "random_state": int(seed),
            "n_jobs": 1,
            "verbose": -1,
            "deterministic": True,
            "force_row_wise": True,
        }
        self.booster_: lgb.LGBMRegressor | None = None

    def _fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.booster_ = lgb.LGBMRegressor(objective="regression", **self.params).fit(x, y)

    def _predict(self, x: np.ndarray) -> np.ndarray:
        assert self.booster_ is not None
        return np.asarray(self.booster_.predict(x), dtype=float)

    def provenance(self) -> dict[str, Any]:
        """Boosting parameters and the fold they were fitted in."""
        base = super().provenance()
        base["params"] = dict(self.params)
        return base
