from src.models.base import BaseForecastModel
from src.models.lgbm_regression_model import LGBMRegressionModel
from src.models.hierarchical_wrapper import WrapperHierarchicalRegressionModel

class LGBMHierarchicalRegressionModel(WrapperHierarchicalRegressionModel):
    """Same constructor as the original hand-rolled hierarchical LightGBM model,
    kept so existing calls and tests keep working; all the logic lives in
    WrapperHierarchicalRegressionModel now."""

    def __init__(
        self,
        feature_cols: list[str],
        hierarchical_cols: list[str],
        cat_cols: list[str] | None = None,
        params: dict | None = None,
        num_boost_round: int = 1000,
        early_stopping_rounds: int = 100,
        log_period: int = 20,
    ):
        self.feature_cols = list(feature_cols)
        self.cat_cols = list(cat_cols or [])
        self.params = {**LGBMRegressionModel.DEFAULT_PARAMS, **(params or {})}
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.log_period = log_period

        super().__init__(
            hierarchical_cols=hierarchical_cols,
            model_factory=lambda: LGBMRegressionModel(
                feature_cols=self.feature_cols,
                cat_cols=self.cat_cols,
                params=self.params,
                num_boost_round=self.num_boost_round,
                early_stopping_rounds=self.early_stopping_rounds,
                log_period=self.log_period,
            ),
        )

    @classmethod
    def load_model(cls, model_dir: str, **kwargs) -> "LGBMHierarchicalRegressionModel":
        """Restore the LightGBM flavour, rebuilding the factory from the config
        the sub-models saved alongside their own boosters."""
        generic = WrapperHierarchicalRegressionModel.load_model(model_dir)
        first = next(iter(next(iter(generic.models_.values())).values()))
        if not isinstance(first, LGBMRegressionModel):
            raise TypeError(
                f"{model_dir} holds {type(first).__name__} sub-models; "
                "load it with WrapperHierarchicalRegressionModel.load_model()."
            )

        model = cls(
            feature_cols=first.feature_cols,
            hierarchical_cols=generic.hierarchical_cols,
            cat_cols=first.cat_cols,
            params=first.params,
            num_boost_round=first.num_boost_round,
            early_stopping_rounds=first.early_stopping_rounds,
            log_period=first.log_period,
        )
        model.models_ = generic.models_
        return model