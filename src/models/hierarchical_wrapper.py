import json
from pathlib import Path
from typing import Any
from collections.abc import Callable

import numpy as np
import pandas as pd

from src.models.base import BaseForecastModel


class WrapperHierarchicalRegressionModel(BaseForecastModel):
    """Turns any BaseForecastModel into a per-group hierarchical ensemble.

    One sub-model is trained per group within each hierarchical level, and the
    per-level forecasts are averaged back into a single array. The wrapper never
    touches the engine internals: it only calls fit / predict / save_model /
    load_model, so LightGBM, a heuristic baseline, or a DL engine all work —
    including another WrapperHierarchicalRegressionModel.

    Parameters
    ----------
    hierarchical_cols:
        Columns whose groups get their own sub-model, one level per column.
    model_factory:
        Zero-argument callable returning a fresh, unfitted BaseForecastModel.
        It owns all engine-specific configuration (features, params, ...).
    """

    def __init__(
        self,
        hierarchical_cols: list[str],
        model_factory: Callable[[], BaseForecastModel],
    ):
        self.hierarchical_cols = list(hierarchical_cols)
        self.model_factory = model_factory
        # {level_col: {group_value: BaseForecastModel}}
        self.models_: dict[str, dict[Any, BaseForecastModel]] = {}

    # ------------------------------------------------------------- internals

    def _new_model(self) -> BaseForecastModel:
        """Create an unfitted sub-model. Anything the engine needs to be
        configured with is baked into the factory by the caller."""
        model = self.model_factory()
        if not isinstance(model, BaseForecastModel):
            raise TypeError(
                f"model_factory returned {type(model).__name__}, "
                "which is not a BaseForecastModel."
            )
        return model

    def _check_fitted(self) -> None:
        if not self.models_:
            raise RuntimeError(
                "Model is not fitted — call fit() or load_model() first."
            )

    def _check_group_cols(self, X: pd.DataFrame, name: str) -> None:
        """Group columns must be NaN-free — NaN keys are silently dropped by
        groupby() and never match at predict time."""
        bad = [c for c in self.hierarchical_cols if X[c].isna().any()]
        if bad:
            raise ValueError(
                f"hierarchical column(s) {bad} contain NaN in {name}; "
                "drop or fill them before fitting."
            )

    @staticmethod
    def _check_index(obj: pd.DataFrame | pd.Series, name: str) -> None:
        """Labels are aligned per group with y.loc[Xg.index]. A duplicated index
        makes .loc return every matching row, so the label vector no longer lines
        up with the group's rows — reject it instead of training on garbage."""
        if not obj.index.is_unique:
            dupes = obj.index[obj.index.duplicated()].unique().tolist()
            raise ValueError(
                f"{name} has a duplicated index ({len(dupes)} repeated label(s), "
                f"e.g. {dupes[:5]}); call reset_index(drop=True) before fitting."
            )

    @staticmethod
    def _json_key(group: Any) -> Any:
        """groupby() hands back numpy scalars, which json cannot serialize.
        Demote them to plain Python so the key survives a save/load round trip
        and still compares equal to the column's values."""
        key = group.item() if isinstance(group, np.generic) else group
        if not isinstance(key, (str, int, float, bool)) or isinstance(key, complex):
            raise TypeError(
                f"hierarchical group key {group!r} ({type(group).__name__}) cannot be "
                "stored in meta.json; cast the column to str/int before fitting."
            )
        return key

    # ------------------------------------------------------------- contract

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series = None,
        X_valid: pd.DataFrame = None,
        y_valid: pd.Series = None,
        **kwargs,
    ) -> "WrapperHierarchicalRegressionModel":
        if y_train is None:
            raise ValueError("y_train is required — the sub-models are supervised.")

        self._check_index(X_train, "X_train")
        self._check_index(y_train, "y_train")
        self._check_group_cols(X_train, "X_train")
        has_valid = X_valid is not None and y_valid is not None
        if has_valid:
            self._check_index(X_valid, "X_valid")
            self._check_index(y_valid, "y_valid")
            self._check_group_cols(X_valid, "X_valid")
        self.models_ = {}

        for col in self.hierarchical_cols:
            self.models_[col] = {}
            for group, Xg in X_train.groupby(col, observed=True):
                yg = y_train.loc[Xg.index]
                model = self._new_model()

                vmask = (X_valid[col] == group).to_numpy() if has_valid else None
                if vmask is not None and vmask.any():
                    # keyword, not positional: engines that ignore a validation
                    # set just swallow these through **kwargs.
                    model.fit(
                        Xg,
                        yg,
                        X_valid=X_valid.loc[vmask],
                        y_valid=y_valid.loc[vmask],
                        **kwargs,
                    )
                else:
                    model.fit(Xg, yg, **kwargs)

                self.models_[col][group] = model
        return self

    def predict(
        self, X_test: pd.DataFrame, fallback: float | None = None
    ) -> np.ndarray:
        """Average the per-level predictions into a single forecast array.

        Follows the BaseForecastModel contract so this model can be swapped
        with the others. A row that could not be routed at any level (unseen
        group, dtype mismatch, or NaN key) has no prediction: it is set to
        `fallback` if given, otherwise left as NaN.
        """
        stacked = np.stack(list(self.predict_by_level(X_test).values()))
        routable = ~np.isnan(stacked).all(axis=0)

        result = np.full(stacked.shape[1], np.nan)
        result[routable] = np.nanmean(stacked[:, routable], axis=0)
        if fallback is not None:
            result[~routable] = fallback
        return result

    def predict_by_level(self, X_test: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return one prediction array per hierarchical level.

        Each row is routed to the model of its group within the level.
        Rows whose group was unseen during training are left as NaN.
        """
        self._check_fitted()
        predictions = {}
        for col, group_models in self.models_.items():
            preds = np.full(len(X_test), np.nan)
            for group, model in group_models.items():
                mask = (X_test[col] == group).to_numpy()
                if mask.any():
                    preds[mask] = model.predict(X_test.loc[mask])
            predictions[col] = preds
        return predictions

    # ------------------------------------------------------------ persistence

    def save_model(self, model_dir: str) -> None:
        """Save every sub-model under model_dir/hierarchical_<col>/ plus a meta.json.

        Each sub-model serializes itself through its own save_model(), so the
        wrapper stays engine-agnostic; meta.json only records the routing table
        (which group is in which file, and which class wrote it).
        """
        self._check_fitted()
        model_dir = Path(model_dir)

        # build the whole routing table first: a key that cannot be serialized must
        # fail before anything is written to disk, not halfway through.
        groups = {
            col: [
                {"key": self._json_key(group), "class": type(submodel).__name__}
                for group, submodel in group_models.items()
            ]
            for col, group_models in self.models_.items()
        }

        model_dir.mkdir(parents=True, exist_ok=True)
        for col, group_models in self.models_.items():
            level_dir = model_dir / f"hierarchical_{col}"
            level_dir.mkdir(exist_ok=True)
            for i, submodel in enumerate(group_models.values(), start=1):
                submodel.save_model(str(level_dir / f"model_group{i}"))

        meta = {
            "hierarchical_cols": self.hierarchical_cols,
            "groups": groups,
        }
        (model_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load_model(
        cls,
        model_dir: str,
        model_factory: Callable[[], BaseForecastModel] | None = None,
    ) -> "WrapperHierarchicalRegressionModel":
        """Rebuild a saved hierarchy.

        Sub-models are restored through their own load_model(), found by class
        name in BaseForecastModel.registry. `model_factory` is only needed if
        you intend to re-fit the loaded object.

        Always returns a plain WrapperHierarchicalRegressionModel — the engine
        configuration lives inside the sub-models, so a subclass that only exists
        to build a factory has nothing left to restore. Subclasses that want their
        own type back override this (see LGBMHierarchicalRegressionModel).
        """
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "meta.json").read_text())

        def _no_factory() -> BaseForecastModel:
            raise RuntimeError(
                "This model was restored from disk without a model_factory; "
                "pass load_model(..., model_factory=...) to be able to re-fit it."
            )

        model = WrapperHierarchicalRegressionModel(
            meta["hierarchical_cols"], model_factory or _no_factory
        )
        for col in model.hierarchical_cols:
            level_dir = model_dir / f"hierarchical_{col}"
            model.models_[col] = {}
            for i, entry in enumerate(meta["groups"][col], start=1):
                name = entry["class"]
                submodel_cls = BaseForecastModel.registry.get(name)
                if submodel_cls is None:
                    raise KeyError(
                        f"sub-model class {name!r} is not defined in this session — "
                        "run the cell that defines it before load_model()."
                    )
                model.models_[col][entry["key"]] = submodel_cls.load_model(
                    str(level_dir / f"model_group{i}")
                )
        return model