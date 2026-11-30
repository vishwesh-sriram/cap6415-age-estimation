"""Regression heads: the small models that turn embeddings into an age.

Used by both cross-validation (scripts/cv_heads.py) and the final pipeline
(src/pipeline.py), so the two are guaranteed to use identical models.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

AGE_MIN, AGE_MAX = 4, 103  # range observed in the training labels


class BlockWeighter(BaseEstimator, TransformerMixin):
    """Rescale each feature block (e.g. all CLIP columns) after standardisation.

    With plain standardisation every column has variance 1, so a block with 2048
    columns (DINOv2-L) has 18x more say in the RBF kernel's distance than a block
    with 110 columns (age-text). Modes:
      none   keep that (block influence proportional to its size d)
      sqrt   block influence proportional to sqrt(d)
      equal  every block has the same total influence
    """

    def __init__(self, block_sizes=None, mode="none"):
        self.block_sizes = block_sizes
        self.mode = mode

    def _factors(self):
        power = {"none": 0.0, "sqrt": 0.25, "equal": 0.5}[self.mode]
        return np.concatenate([np.full(d, d ** -power) for d in self.block_sizes])

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X if self.block_sizes is None or self.mode == "none" else X * self._factors()

    def effective_dim(self, n_features):
        """Total variance after weighting, used to scale the RBF gamma grid."""
        if self.block_sizes is None or self.mode == "none":
            return n_features
        return float(np.sum(self._factors() ** 2))


def make_search(head: str, n_features: int, block_sizes=None, block_weight: str = "none") -> GridSearchCV:
    """Pipeline (standardise X -> weight blocks -> head, with y standardised too) plus its grid.

    GridSearchCV tries every combination with 5-fold GroupKFold on whatever data it is
    given, then refits the best one on all of that data.
    """
    weighter = BlockWeighter(block_sizes, block_weight)
    n_features = weighter.effective_dim(n_features)  # so the gamma grid stays sensible after weighting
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
    model = TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), weighter, est), transformer=StandardScaler())
    grid = {f"regressor__{est.__class__.__name__.lower()}__{k}": v for k, v in grid.items()}
    return GridSearchCV(model, grid, cv=GroupKFold(n_splits=5), scoring="neg_root_mean_squared_error", n_jobs=-1)


def clip_ages(pred):
    return np.clip(pred, AGE_MIN, AGE_MAX)
