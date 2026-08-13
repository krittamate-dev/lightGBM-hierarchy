from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Any

class BaseForecastModel(ABC):
    """
    The strict contract for all M5 forecasting models.
    Guarantees seamless swapping between Baseline, ML, and DL engines.
    """
    
    @abstractmethod
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series = None, **kwargs) -> Any:
        """Trains the model or validates the heuristic state."""
        pass

    @abstractmethod
    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """Generates the forecasting array."""
        pass

    @abstractmethod
    def save_model(self, path: str) -> None:
        """Serializes the model state to disk for MLflow or deployment."""
        pass

    @classmethod
    @abstractmethod
    def load_model(cls, path: str) -> 'BaseForecastModel':
        """Instantiates a fitted model from a saved state."""
        pass