"""Shared fixtures and helpers for the hierarchical model suites.

Originally the runner cell at the bottom of
`notebooks/03_WrapperHierarchicalRegressionModel.ipynb`, which had to dig the
classes out of the .ipynb; here they are imported from `src` like any other
package.
"""

import json
from contextlib import contextmanager
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.models import BaseForecastModel, LGBMHierarchicalRegressionModel, LGBMRegressionModel

FEATURES = ["f1", "f2"]
HIER = ["state", "dept"]
# small data -> loosen LightGBM's leaf constraints so every group can actually learn
PARAMS = {
    "learning_rate": 0.3,
    "min_data_in_leaf": 2,
    "min_data_in_bin": 1,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}

# per-group target level: the y of a row is decided ONLY by its state group,
# so a correctly isolated per-group model must predict that constant.
STATE_LEVEL = {"CA": 100.0, "TX": 200.0, "WI": 300.0}


def approx(a, b, tol=1e-9):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol,
                       equal_nan=True)


# ---------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def quiet_lightgbm():
    """Silence the per-booster training chatter, then hand the logger back."""
    previous = lgb.basic._LOGGER
    lgb.register_logger(
        type("Quiet", (), {"info": lambda *a: None, "warning": lambda *a: None})()
    )
    try:
        yield
    finally:
        lgb.register_logger(previous)


@pytest.fixture
def make_data():
    def _make_data(n=240, seed=0, index=None):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame(
            {
                "f1": rng.normal(size=n),
                "f2": rng.normal(size=n),
                "state": rng.choice(list(STATE_LEVEL), size=n),
                "dept": rng.choice(["FOODS", "HOBBIES"], size=n),
                "noise_col": rng.normal(size=n),  # never declared as a feature
            }
        )
        y = pd.Series([STATE_LEVEL[s] for s in df["state"]], name="y", dtype=float)
        if index is not None:
            df.index = index
            y.index = index
        return df, y

    return _make_data


@pytest.fixture
def new_model():
    def _new_model(**kw):
        kw.setdefault("feature_cols", FEATURES)
        kw.setdefault("hierarchical_cols", HIER)
        kw.setdefault("params", PARAMS)
        kw.setdefault("num_boost_round", 30)
        kw.setdefault("early_stopping_rounds", 5)
        return LGBMHierarchicalRegressionModel(**kw)

    return _new_model


@pytest.fixture
def fitted_model(make_data, new_model):
    def _fitted_model(**kw):
        X, y = make_data()
        return new_model(**kw).fit(X, y), X, y

    return _fitted_model


@pytest.fixture
def spy_on_submodel_fit():
    """Record the exact (X, y) every sub-model is trained on.

    lightgbm.Booster exposes no row count, so isolation is checked by taping
    the sub-model's fit() instead.
    """

    @contextmanager
    def _spy():
        original = LGBMRegressionModel.fit

        def recording_fit(self, X_train, y_train=None, X_valid=None, y_valid=None, **kw):
            self.seen_X_, self.seen_y_ = X_train, y_train
            self.seen_Xv_, self.seen_yv_ = X_valid, y_valid
            return original(self, X_train, y_train, X_valid, y_valid, **kw)

        LGBMRegressionModel.fit = recording_fit
        try:
            yield
        finally:
            LGBMRegressionModel.fit = original

    return _spy


# ------------------------------------------------- a deliberately non-LGBM engine


class ConstantMeanModel(BaseForecastModel):
    """A deliberately un-LightGBM engine: no features, no boosters, no validation
    support. It exists to prove the wrapper only relies on the contract."""

    def __init__(self, offset: float = 0.0):
        self.offset = offset
        self.value_: float | None = None
        self.seen_kwargs_: set[str] = set()

    def fit(self, X_train, y_train=None, **kwargs):
        if y_train is None:
            raise ValueError("y_train is required.")
        self.seen_kwargs_ = set(kwargs)  # X_valid / y_valid land here and are ignored
        self.value_ = float(y_train.mean()) + self.offset
        return self

    def predict(self, X_test):
        if self.value_ is None:
            raise RuntimeError("Model is not fitted.")
        return np.full(len(X_test), self.value_, dtype=float)

    def save_model(self, path):
        path = Path(str(path) + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"offset": self.offset, "value": self.value_}))

    @classmethod
    def load_model(cls, path):
        state = json.loads(Path(str(path) + ".json").read_text())
        model = cls(offset=state["offset"])
        model.value_ = state["value"]
        return model


def mean_model_factory(offset: float = 0.0):
    return lambda: ConstantMeanModel(offset=offset)
