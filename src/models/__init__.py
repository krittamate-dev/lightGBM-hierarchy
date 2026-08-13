"""Forecasting models sharing the `BaseForecastModel` contract.

Importing this package imports every engine, which is what fills
`BaseForecastModel.registry`. `WrapperHierarchicalRegressionModel.load_model()`
looks sub-model classes up in that registry by name, so it can only rebuild a
class that has been imported — keeping the imports here means anything reachable
through `src.models` is always loadable.
"""

from src.models.base import BaseForecastModel
from src.models.lgbm_regression_model import LGBMRegressionModel
from src.models.hierarchical_wrapper import WrapperHierarchicalRegressionModel
from src.models.lgbm_hierarchical_regression_model import (
    LGBMHierarchicalRegressionModel,
)

__all__ = [
    "BaseForecastModel",
    "LGBMRegressionModel",
    "WrapperHierarchicalRegressionModel",
    "LGBMHierarchicalRegressionModel",
]
