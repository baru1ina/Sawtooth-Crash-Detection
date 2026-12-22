from dataclasses import dataclass

import numpy as np


@dataclass
class ColumnSubsetClassifier:
    """Apply a fold-local non-constant feature mask before prediction."""

    model: object
    feature_mask: np.ndarray

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.asarray(X)[:, self.feature_mask])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(np.asarray(X)[:, self.feature_mask])
