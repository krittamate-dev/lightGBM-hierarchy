"""Correctness suite for LGBMHierarchicalRegressionModel.

The original hand-rolled hierarchical LightGBM suite, now running on top of
WrapperHierarchicalRegressionModel — proof that the refactor did not regress.
"""

import numpy as np
import pandas as pd
import pytest

from src.models import LGBMHierarchicalRegressionModel
from tests.conftest import FEATURES, HIER, STATE_LEVEL, approx


def test_one_model_per_group(fitted_model):
    """models_ must hold exactly one sub-model per (level, group)."""
    model, X, _ = fitted_model()
    assert set(model.models_) == set(HIER), model.models_.keys()
    for col in HIER:
        assert set(model.models_[col]) == set(X[col].unique()), col


def test_submodels_see_only_their_group_rows(make_data, new_model, spy_on_submodel_fit):
    """Every sub-model must be trained on exactly its own group's rows and labels."""
    X, y = make_data()
    with spy_on_submodel_fit():
        model = new_model().fit(X, y)

    for col in HIER:
        for group, sub in model.models_[col].items():
            mask = X[col] == group
            assert set(sub.seen_X_[col].unique()) == {group}, (col, group)
            assert len(sub.seen_X_) == int(mask.sum()), (
                col, group, len(sub.seen_X_), int(mask.sum())
            )
            assert sub.seen_X_.index.equals(X.index[mask]), (col, group)
            assert approx(sub.seen_y_.to_numpy(), y[mask].to_numpy()), (col, group)
        # the level as a whole must cover every training row exactly once
        total = sum(len(s.seen_X_) for s in model.models_[col].values())
        assert total == len(X), (col, total, len(X))


def test_group_isolation_is_learned(fitted_model):
    """Each state model must reproduce its own level, not the global mean (200)."""
    model, X, _ = fitted_model()
    preds = model.predict_by_level(X)["state"]
    for group, level in STATE_LEVEL.items():
        mask = (X["state"] == group).to_numpy()
        got = preds[mask].mean()
        assert abs(got - level) < 5.0, (group, got, level)


def test_routing_matches_manual_submodel_call(fitted_model):
    """predict_by_level must route each row to its own group's booster."""
    model, X, _ = fitted_model()
    by_level = model.predict_by_level(X)
    for col in HIER:
        for group, sub in model.models_[col].items():
            mask = (X[col] == group).to_numpy()
            assert approx(by_level[col][mask], sub.predict(X.loc[mask])), (col, group)
        assert not np.isnan(by_level[col]).any(), col


def test_predict_is_nanmean_over_levels(fitted_model):
    model, X, _ = fitted_model()
    by_level = model.predict_by_level(X)
    expected = np.nanmean(np.stack(list(by_level.values())), axis=0)
    assert approx(model.predict(X), expected)


def test_unseen_group_is_nan_and_fallback_applies(fitted_model):
    """A row whose group is unknown at every level has no prediction."""
    model, X, _ = fitted_model()
    X_new = X.head(3).copy()
    X_new["state"] = "ZZ"
    X_new["dept"] = "UNKNOWN"

    out = model.predict(X_new)
    assert np.isnan(out).all(), out
    assert approx(model.predict(X_new, fallback=0.0), np.zeros(3))


def test_partially_unseen_row_uses_the_levels_that_matched(fitted_model):
    """Unknown state but known dept -> the mean must come from the dept level only."""
    model, X, _ = fitted_model()
    X_new = X.head(5).copy()
    X_new["state"] = "ZZ"

    by_level = model.predict_by_level(X_new)
    assert np.isnan(by_level["state"]).all()
    assert not np.isnan(by_level["dept"]).any()
    assert approx(model.predict(X_new), by_level["dept"])


def test_nan_in_hierarchical_column_raises(make_data, new_model):
    """NaN keys are dropped by groupby(), so fit() must reject them up front."""
    X, y = make_data()
    X = X.copy()
    X.loc[X.index[:3], "state"] = np.nan
    with pytest.raises(ValueError, match="state"):
        new_model().fit(X, y)

    # ... and the same check must run on the validation frame
    X_ok, y_ok = make_data()
    X_bad, y_bad = make_data(n=60, seed=1)
    X_bad = X_bad.copy()
    X_bad.loc[X_bad.index[:2], "dept"] = np.nan
    with pytest.raises(ValueError, match="dept"):
        new_model().fit(X_ok, y_ok, X_bad, y_bad)


def test_y_is_aligned_by_index_not_by_position(make_data, new_model):
    """A shuffled y with matching index must give byte-identical predictions."""
    idx = pd.Index([f"id_{i}" for i in range(240)])
    X, y = make_data(index=idx)

    base = new_model().fit(X, y)
    shuffled = y.sample(frac=1.0, random_state=7)  # same labels, scrambled order
    other = new_model().fit(X, shuffled)

    assert approx(base.predict(X), other.predict(X))

    # sanity: genuinely misaligned labels must NOT give the same answer
    broken = pd.Series(y.to_numpy()[::-1], index=idx)
    assert not approx(base.predict(X), new_model().fit(X, broken).predict(X))


def test_duplicate_index_is_rejected_upfront(make_data, new_model, spy_on_submodel_fit):
    """fit() aligns labels with y_train.loc[Xg.index]; a duplicated index makes .loc
    return every matching row, so the label vector no longer lines up with the group.
    Every input frame must be rejected before any booster is trained, with a message
    that names the offending frame.
    """
    dup = pd.Index([0] * 60)
    uniq = pd.RangeIndex(60)
    X_ok, y_ok = make_data(n=60, seed=3, index=uniq)
    Xv_ok, yv_ok = make_data(n=60, seed=4, index=uniq)

    cases = {
        "X_train": lambda m: m.fit(X_ok.set_axis(dup), y_ok),
        "y_train": lambda m: m.fit(X_ok, y_ok.set_axis(dup)),
        "X_valid": lambda m: m.fit(X_ok, y_ok, Xv_ok.set_axis(dup), yv_ok),
        "y_valid": lambda m: m.fit(X_ok, y_ok, Xv_ok, yv_ok.set_axis(dup)),
    }
    for name, call in cases.items():
        model = new_model()
        # a low-level exception from deep inside the engine also fails here, which is
        # the point: the frame must be rejected before any booster is trained.
        with pytest.raises(ValueError, match=rf"{name}.*[Ii]ndex"):
            with spy_on_submodel_fit():
                call(model)
        assert not model.models_, f"{name}: rejected but models_ was left behind"

    # a unique but non-monotonic / non-default index must still be fine
    shuffled = pd.Index(np.random.default_rng(0).permutation(60))
    new_model().fit(X_ok.set_axis(shuffled), y_ok.set_axis(shuffled))


def test_validation_split_is_routed_per_group(make_data, new_model, spy_on_submodel_fit):
    """Early stopping must use only the validation rows of the same group."""
    X, y = make_data()
    Xv, yv = make_data(n=120, seed=99)
    with spy_on_submodel_fit():
        model = new_model().fit(X, y, Xv, yv)

    for col in HIER:
        for group, sub in model.models_[col].items():
            vmask = Xv[col] == group
            assert sub.seen_Xv_ is not None, (col, group)
            assert set(sub.seen_Xv_[col].unique()) == {group}, (col, group)
            assert len(sub.seen_Xv_) == int(vmask.sum()), (col, group)
            assert approx(sub.seen_yv_.to_numpy(), yv[vmask].to_numpy()), (col, group)
            assert sub.booster_.best_iteration > 0, (col, group)
    assert not np.isnan(model.predict(Xv)).any()


def test_validation_with_non_default_index(make_data, new_model):
    """X_valid.loc[<bool array>] must not depend on X_valid's index labels."""
    X, y = make_data()
    Xv, yv = make_data(n=120, seed=99, index=pd.RangeIndex(1000, 1120))
    model = new_model().fit(X, y, Xv, yv)
    assert not np.isnan(model.predict(Xv)).any()


def test_group_with_no_validation_rows_still_trains(make_data, new_model):
    """A group missing from X_valid must fall back to training without early stopping."""
    X, y = make_data()
    Xv, yv = make_data(n=120, seed=99)
    keep = (Xv["state"] != "WI").to_numpy()
    Xv, yv = Xv.loc[keep], yv.loc[keep]

    model = new_model().fit(X, y, Xv, yv)
    assert "WI" in model.models_["state"]
    assert model.models_["state"]["WI"].booster_.best_iteration in (0, 30)


def test_feature_selection_ignores_extra_columns(fitted_model):
    """Only feature_cols may reach the booster, in that order."""
    model, X, _ = fitted_model()
    for col in HIER:
        for sub in model.models_[col].values():
            assert sub.booster_.feature_name() == FEATURES, sub.booster_.feature_name()

    scrambled = X[["noise_col", "f2", "dept", "f1", "state"]]
    assert approx(model.predict(scrambled), model.predict(X))


def test_categorical_features_are_handled(make_data, new_model):
    X, y = make_data()
    X = X.copy()
    X["dept"] = X["dept"].astype("category")
    model = new_model(feature_cols=FEATURES + ["dept"], cat_cols=["dept"]).fit(X, y)
    assert not np.isnan(model.predict(X)).any()


def test_categorical_hierarchical_col_uses_observed_groups(make_data, new_model):
    """An unused category must not produce an empty sub-model."""
    X, y = make_data()
    X = X.copy()
    X["state"] = pd.Categorical(X["state"], categories=["CA", "TX", "WI", "NEVER"])
    model = new_model().fit(X, y)
    assert "NEVER" not in model.models_["state"], model.models_["state"].keys()
    assert set(model.models_["state"]) == set(STATE_LEVEL)


def test_integer_hierarchical_keys_survive_save_load(make_data, new_model, tmp_path):
    """Group keys coming out of groupby() are numpy scalars -> json/round-trip risk."""
    X, y = make_data()
    X = X.copy()
    X["dept"] = (X["dept"] == "FOODS").astype("int64")  # int64 group keys
    model = new_model().fit(X, y)
    expected = model.predict(X)

    model.save_model(str(tmp_path / "m"))
    loaded = LGBMHierarchicalRegressionModel.load_model(str(tmp_path / "m"))
    got = loaded.predict(X)
    assert not np.isnan(got).any(), "int group keys no longer match after reload"
    assert approx(got, expected)


def test_save_load_roundtrip_is_exact(make_data, new_model, tmp_path):
    X, y = make_data()
    Xv, yv = make_data(n=120, seed=99)
    model = new_model().fit(X, y, Xv, yv)
    expected_level = model.predict_by_level(Xv)
    expected = model.predict(Xv)

    model.save_model(str(tmp_path / "m"))
    loaded = LGBMHierarchicalRegressionModel.load_model(str(tmp_path / "m"))

    assert isinstance(loaded, LGBMHierarchicalRegressionModel), type(loaded)
    assert loaded.hierarchical_cols == model.hierarchical_cols
    assert loaded.feature_cols == model.feature_cols
    assert loaded.cat_cols == model.cat_cols
    assert loaded.params == model.params
    for col in HIER:
        assert set(loaded.models_[col]) == set(model.models_[col]), col
        for sub in loaded.models_[col].values():
            # the sub-model rebuilt itself from its own meta, engine config included
            assert sub.feature_cols == FEATURES, sub.feature_cols
            assert sub.params == model.params

    got_level = loaded.predict_by_level(Xv)
    for col in HIER:
        assert approx(got_level[col], expected_level[col]), col
    assert approx(loaded.predict(Xv), expected)


def test_saved_boosters_are_not_swapped_between_groups(make_data, new_model, tmp_path):
    """model_group<i> <-> group name mapping must be stable across save/load."""
    X, y = make_data()
    model = new_model().fit(X, y)

    model.save_model(str(tmp_path / "m"))
    loaded = LGBMHierarchicalRegressionModel.load_model(str(tmp_path / "m"))
    for group in model.models_["state"]:
        a = model.models_["state"][group].predict(X.head(20))
        b = loaded.models_["state"][group].predict(X.head(20))
        assert approx(a, b), f"booster for state={group} was remapped"


def test_refit_replaces_previous_groups(make_data, new_model):
    """fit() must reset models_, not accumulate stale groups."""
    X, y = make_data()
    model = new_model().fit(X, y)
    keep = (X["state"] != "WI").to_numpy()
    model.fit(X.loc[keep], y.loc[keep])
    assert "WI" not in model.models_["state"], model.models_["state"].keys()


def test_predict_before_fit_raises(make_data, new_model, tmp_path):
    X, _ = make_data(n=10)
    for call in (
        lambda: new_model().predict(X),
        lambda: new_model().predict_by_level(X),
        lambda: new_model().save_model(str(tmp_path / "should_not_exist_hier")),
    ):
        with pytest.raises(RuntimeError):
            call()


def test_fit_without_labels_raises(make_data, new_model):
    X, _ = make_data(n=10)
    with pytest.raises(ValueError, match="y_train"):
        new_model().fit(X)


def test_predict_output_shape_and_dtype(fitted_model):
    model, X, _ = fitted_model()
    out = model.predict(X)
    assert isinstance(out, np.ndarray) and out.shape == (len(X),) and out.dtype == float
    assert model.predict(X.head(1)).shape == (1,)
