"""Regression heads: the small models that turn embeddings into an age.

Used by both cross-validation (scripts/cv_heads.py) and the final pipeline
(src/pipeline.py), so the two are guaranteed to use identical models.
"""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

AGE_MIN, AGE_MAX = 4, 103  # range observed in the training labels


def make_search(head: str, n_features: int) -> GridSearchCV:
    """Pipeline (standardise X -> head, with y standardised too) plus its hyperparameter grid.

    GridSearchCV tries every combination with 5-fold GroupKFold on whatever data it is
    given, then refits the best one on all of that data.
    """
    if head == "ridge":
        est, grid = Ridge(), {"alpha": np.logspace(0, 5, 16)}
    elif head == "kernel_ridge":
        est, grid = KernelRidge(kernel="rbf"), {"alpha": [0.003, 0.01, 0.03, 0.1, 0.3],
                                                "gamma": [g / n_features for g in (0.0625, 0.125, 0.25, 0.5, 1)]}
    elif head == "svr":
        est, grid = SVR(kernel="rbf"), {"C": [1, 3, 10, 30], "epsilon": [0.05, 0.1, 0.2],
                                        "gamma": [g / n_features for g in (0.5, 1, 2)]}
    else:
        raise ValueError(f"Unknown head: {head}")
    model = TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), est), transformer=StandardScaler())
    grid = {f"regressor__{est.__class__.__name__.lower()}__{k}": v for k, v in grid.items()}
    return GridSearchCV(model, grid, cv=GroupKFold(n_splits=5), scoring="neg_root_mean_squared_error", n_jobs=-1)


def clip_ages(pred):
    return np.clip(pred, AGE_MIN, AGE_MAX)
