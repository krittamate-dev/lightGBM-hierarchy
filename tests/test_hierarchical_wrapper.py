"""Correctness suite for WrapperHierarchicalRegressionModel driven by engines
that are not LightGBM — proof that the wrapper only relies on the contract.

`ConstantMeanModel`'s per-group means are exact, so routing can be checked to
the last digit instead of within a tolerance.
"""

import numpy as np
import pandas as pd
import pytest

from src.models import LGBMRegressionModel, WrapperHierarchicalRegressionModel
from tests.conftest import (
    FEATURES,
    HIER,
    PARAMS,
    ConstantMeanModel,
    approx,
    mean_model_factory,
)


def test_wrapper_runs_a_non_lgbm_engine(make_data):
    """Per-group means are exact, so routing can be checked to the last digit."""
    X, y = make_data()
    model = WrapperHierarchicalRegressionModel(HIER, mean_model_factory()).fit(X, y)

    by_level = model.predict_by_level(X)
    for col in HIER:
        expected = y.groupby(X[col]).transform("mean").to_numpy()
        assert approx(by_level[col], expected), col
    assert approx(
        model.predict(X), np.mean(np.stack([by_level[c] for c in HIER]), axis=0)
    )


def test_engine_without_validation_support_still_fits(make_data):
    """X_valid / y_valid are passed as keywords, so an engine that does not know
    about them absorbs them in **kwargs instead of crashing."""
    X, y = make_data()
    Xv, yv = make_data(n=120, seed=99)
    model = WrapperHierarchicalRegressionModel(HIER, mean_model_factory()).fit(X, y, Xv, yv)

    for sub in model.models_["state"].values():
        assert sub.seen_kwargs_ == {"X_valid", "y_valid"}, sub.seen_kwargs_
    assert not np.isnan(model.predict(Xv)).any()


def test_non_lgbm_engine_survives_save_load(make_data, tmp_path):
    """The wrapper delegates persistence, so a foreign engine round-trips too."""
    X, y = make_data()
    model = WrapperHierarchicalRegressionModel(
        HIER, mean_model_factory(offset=1.5)
    ).fit(X, y)
    expected = model.predict(X)

    model.save_model(str(tmp_path / "m"))
    loaded = WrapperHierarchicalRegressionModel.load_model(str(tmp_path / "m"))

    for col in HIER:
        assert set(loaded.models_[col]) == set(model.models_[col]), col
        for sub in loaded.models_[col].values():
            assert isinstance(sub, ConstantMeanModel), type(sub)
            assert sub.offset == 1.5
    assert approx(loaded.predict(X), expected)


def test_mixed_engines_reload_as_their_own_class(make_data, tmp_path):
    """meta.json records the class per group, so a heterogeneous hierarchy reloads."""
    X, y = make_data()
    engines = iter([lambda: ConstantMeanModel(), lambda: ConstantMeanModel(offset=7.0)])

    model = WrapperHierarchicalRegressionModel(["dept"], lambda: next(engines)())
    model.fit(X, y)
    model.models_["dept"]["FOODS"] = LGBMRegressionModel(
        feature_cols=FEATURES, params=PARAMS, num_boost_round=5
    ).fit(X.loc[X["dept"] == "FOODS"], y.loc[X["dept"] == "FOODS"])
    expected = model.predict(X)

    model.save_model(str(tmp_path / "m"))
    loaded = WrapperHierarchicalRegressionModel.load_model(str(tmp_path / "m"))
    assert isinstance(loaded.models_["dept"]["FOODS"], LGBMRegressionModel)
    assert isinstance(loaded.models_["dept"]["HOBBIES"], ConstantMeanModel)
    assert approx(loaded.predict(X), expected)


def test_wrapper_can_wrap_itself(make_data, tmp_path):
    """The wrapper is itself a BaseForecastModel -> nested hierarchies work."""
    X, y = make_data()
    model = WrapperHierarchicalRegressionModel(
        ["state"],
        lambda: WrapperHierarchicalRegressionModel(["dept"], mean_model_factory()),
    ).fit(X, y)

    # outer level = state, inner level = dept -> the (state, dept) cell mean
    expected = y.groupby([X["state"], X["dept"]]).transform("mean").to_numpy()
    assert approx(model.predict(X), expected)

    model.save_model(str(tmp_path / "m"))
    loaded = WrapperHierarchicalRegressionModel.load_model(str(tmp_path / "m"))
    assert isinstance(loaded.models_["state"]["CA"], WrapperHierarchicalRegressionModel)
    assert approx(loaded.predict(X), expected)


def test_loaded_model_refuses_to_refit_without_a_factory(make_data, tmp_path):
    """A factory cannot be serialized; re-fitting must fail loudly, not silently."""
    X, y = make_data()
    model = WrapperHierarchicalRegressionModel(HIER, mean_model_factory()).fit(X, y)

    model.save_model(str(tmp_path / "m"))

    loaded = WrapperHierarchicalRegressionModel.load_model(str(tmp_path / "m"))
    with pytest.raises(RuntimeError, match="model_factory"):
        loaded.fit(X, y)

    # ... and passing one at load time makes the object fully usable again
    refittable = WrapperHierarchicalRegressionModel.load_model(
        str(tmp_path / "m"), model_factory=mean_model_factory()
    )
    assert approx(refittable.fit(X, y).predict(X), model.predict(X))


def test_factory_must_return_a_base_forecast_model(make_data):
    X, y = make_data(n=30)
    with pytest.raises(TypeError, match="BaseForecastModel"):
        WrapperHierarchicalRegressionModel(HIER, lambda: object()).fit(X, y)


def test_unserializable_group_key_fails_at_save_with_a_clear_message(make_data, tmp_path):
    """Timestamp keys would silently break the json routing table."""
    X, y = make_data(n=60)
    X = X.copy()
    X["day"] = pd.to_datetime("2024-01-01") + pd.to_timedelta(np.arange(60) % 3, "D")

    model = WrapperHierarchicalRegressionModel(["day"], mean_model_factory()).fit(X, y)
    with pytest.raises(TypeError, match=r"meta\.json"):
        model.save_model(str(tmp_path / "m"))


def test_engine_stays_swappable_behind_the_same_call_site(make_data):
    """The whole point: same wrapper code path, three different engines."""
    X, y = make_data()
    factories = {
        "mean": mean_model_factory(),
        "lgbm": lambda: LGBMRegressionModel(
            feature_cols=FEATURES, params=PARAMS, num_boost_round=10
        ),
        "nested": lambda: WrapperHierarchicalRegressionModel(
            ["dept"], mean_model_factory()
        ),
    }
    for name, factory in factories.items():
        out = (
            WrapperHierarchicalRegressionModel(["state"], factory).fit(X, y).predict(X)
        )
        assert out.shape == (len(X),) and not np.isnan(out).any(), name
