# -----------------------------------------------
#  SIMPLE LIGHTGBM REGRESSION MODEL  (unchanged — one possible sub-model)
# -----------------------------------------------


import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.base import BaseForecastModel


class LGBMRegressionModel(BaseForecastModel):
    """LightGBM forecasting engine."""

    DEFAULT_PARAMS = {
        "objective": "regression",
        "metric": "rmse",
        "num_leaves": 31,
        "learning_rate": 0.1,
        "verbose": -1,
    }

    def __init__(
        self,
        feature_cols: list[str],
        cat_cols: list[str] | None = None,
        params: dict | None = None,
        num_boost_round: int = 1000,
        early_stopping_rounds: int = 100,
        log_period: int = 20,
    ):
        self.feature_cols = list(feature_cols)
        self.cat_cols = list(cat_cols or [])
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.log_period = log_period
        self.booster_: lgb.Booster | None = None

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select the model features and cast categorical columns to 'category'."""
        X_out = X[self.feature_cols].copy()
        if self.cat_cols:
            X_out[self.cat_cols] = X_out[self.cat_cols].astype("category")
        return X_out

    def _check_fitted(self) -> None:
        if self.booster_ is None:
            raise RuntimeError(
                "Model is not fitted — call fit() or load_model() first."
            )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series = None,
        X_valid: pd.DataFrame = None,
        y_valid: pd.Series = None,
        **kwargs,
    ) -> "LGBMRegressionModel":
        if y_train is None:
            raise ValueError("LightGBM is a supervised model — y_train is required.")

        train_set = lgb.Dataset(self._prepare(X_train), label=y_train)

        valid_sets, valid_names, callbacks = [], [], []
        if X_valid is not None and y_valid is not None:
            valid_sets = [
                lgb.Dataset(self._prepare(X_valid), label=y_valid, reference=train_set)
            ]
            valid_names = ["valid"]
            callbacks = [
                lgb.early_stopping(self.early_stopping_rounds),
                lgb.log_evaluation(self.log_period),
            ]

        self.booster_ = lgb.train(
            self.params,
            train_set,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
            **kwargs,
        )
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        return self.booster_.predict(
            self._prepare(X_test),
            num_iteration=self.booster_.best_iteration or None,
        )

    def save_model(self, path: str) -> None:
        """Save the booster (.txt) and its config (.meta.json) so it can be fully reloaded."""
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.booster_.save_model(
            str(path), num_iteration=self.booster_.best_iteration or None
        )
        meta = {
            "feature_cols": self.feature_cols,
            "cat_cols": self.cat_cols,
            "params": self.params,
            "num_boost_round": self.num_boost_round,
            "early_stopping_rounds": self.early_stopping_rounds,
            "log_period": self.log_period,
        }
        path.with_suffix(path.suffix + ".meta.json").write_text(
            json.dumps(meta, indent=2)
        )

    @classmethod
    def load_model(cls, path: str) -> "LGBMRegressionModel":
        path = Path(path)
        meta = json.loads(path.with_suffix(path.suffix + ".meta.json").read_text())

        model = cls(**meta)
        model.booster_ = lgb.Booster(model_file=str(path))
        return model