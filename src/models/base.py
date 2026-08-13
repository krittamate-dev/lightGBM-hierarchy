from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Any


class BaseForecastModel(ABC):
    """
    The strict contract for all M5 forecasting models.
    Guarantees seamless swapping between Baseline, ML, and DL engines.
    """

    #: {class name: class}. Filled automatically for every subclass so that
    #: WrapperHierarchicalRegressionModel.load_model() can rebuild the sub-models
    #: it saved without being told which engine they came from.
    registry: dict[str, type["BaseForecastModel"]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        BaseForecastModel.registry[cls.__name__] = cls

    @abstractmethod
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series = None, **kwargs) -> Any:
        """Trains the model or validates the heuristic state.

        Optional keyword convention (used by the hierarchical wrapper for early
        stopping): `X_valid` / `y_valid`. Engines that cannot use a validation
        set simply let them fall into **kwargs and ignore them.
        """
        pass

    @abstractmethod
    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """Generates the forecasting array."""
        pass

    @abstractmethod
    def save_model(self, path: str) -> None:
        """Serializes the model state to disk for MLflow or deployment.

        `path` is a stem the model owns: it may write that exact file, sibling
        files derived from it, or a directory at that location.
        """
        pass

    @classmethod
    @abstractmethod
    def load_model(cls, path: str) -> "BaseForecastModel":
        """Instantiates a fitted model from a saved state."""
        pass
