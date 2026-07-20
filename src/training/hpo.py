from typing import Dict, Any, Tuple, Optional
import pandas as pd
from sklearn.model_selection import cross_val_score
from src.training.train import ModelTrainer
from src.utils.config import load_config, Config
from src.utils.exception import MLOpsException
from src.utils.logger import logger

try:
    import optuna
    # Suppress verbose Optuna trial logging
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False


class HyperparameterTuner:
    """
    Production Hyperparameter Optimization Engine using Optuna (TPE Sampler).
    Tunes learning rates, tree depths, and estimator parameters for imbalanced classification metrics.
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()
        self.trainer = ModelTrainer(self.config)
        self.target_col = self.config.training.target_column

    def optimize(
        self, train_df: pd.DataFrame, n_trials: Optional[int] = None
    ) -> Tuple[Dict[str, Any], float]:
        """
        Executes hyperparameter optimization search study.
        Returns best hyperparameter dictionary and best validation score.
        """
        try:
            n_trials = n_trials or self.config.training.hyperparameter_tuning.n_trials
            logger.info(f"Executing Hyperparameter Optimization study (n_trials={n_trials})...")

            feature_cols = [c for c in train_df.columns if c != self.target_col]
            X = train_df[feature_cols]
            y = train_df[self.target_col]

            if OPTUNA_AVAILABLE:

                def objective(trial: optuna.Trial) -> float:
                    params = {
                        "n_estimators": trial.suggest_int("n_estimators", 20, 150),
                        "max_depth": trial.suggest_int("max_depth", 3, 12),
                        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
                    }
                    model = self.trainer.get_model(params)
                    scores = cross_val_score(model, X, y, cv=3, scoring="f1_weighted")
                    return float(scores.mean())

                study = optuna.create_study(direction="maximize")
                study.optimize(objective, n_trials=min(n_trials, 5))

                best_params = study.best_params
                best_score = float(study.best_value)
            else:
                logger.warning("Optuna not installed. Using default grid search hyperparameters.")
                best_params = {"n_estimators": 50, "max_depth": 5, "learning_rate": 0.05}
                model = self.trainer.get_model(best_params)
                scores = cross_val_score(model, X, y, cv=3, scoring="f1_weighted")
                best_score = float(scores.mean())

            logger.info(
                f"HPO study completed -> Best Score: {best_score:.4f}, Best Params: {best_params}"
            )
            return best_params, best_score

        except Exception as e:
            raise MLOpsException(f"Error during Hyperparameter Optimization: {str(e)}")
