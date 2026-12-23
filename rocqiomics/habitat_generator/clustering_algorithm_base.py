from abc import ABC, abstractmethod
import warnings

import numpy as np

class VoxelClusteringAlgorithm(ABC):
    def __init__(self, n_clusters, mean_=None, std_=None, batch_size=None, weights=None):
        self.n_clusters = n_clusters
        self.model = None
        self.mean_ = mean_
        self.std_ = std_
        self.batch_size_ = batch_size
        self.weights = None if weights is None else np.asarray(weights, dtype=float)

    def fit(self, X):
        X = X[self._valid_rows(X)]
        if len(X) == 0:
            raise ValueError("No rows without NaNs to fit.")
        X = self._apply_normalization_and_weights(X)
        self._init_model()
        self.model.fit(X)
        return self
    
    def fit_predict(self, X):
        self.fit(X)
        return self.predict(X)

    def partial_fit(self, X):
        X = X[self._valid_rows(X)]
        if len(X) == 0:
            return
        if self.model is None:
            self._init_model()
        X = self._apply_normalization_and_weights(X)
        self.model.partial_fit(X)

    def predict(self, X):
        # Rows with NaNs are skipped and keep label -1, which becomes 0 after move_up_labels
        valid = self._valid_rows(X)
        labels = np.full(len(X), -1, dtype=int)
        if valid.any():
            labels[valid] = self._predict_labels(self._apply_normalization_and_weights(X[valid]))
        return self.move_up_labels(labels)

    def _predict_labels(self, X):
        # Labels (starting at 0) for rows that are already normalized and free of NaNs
        return self.model.predict(X)

    @staticmethod
    def _valid_rows(X):
        valid = ~np.isnan(X).any(axis=1)
        n_invalid = len(valid) - np.count_nonzero(valid)
        if n_invalid > 0:
            warnings.warn(f"NaNs detected in {n_invalid} of {len(valid)} rows. These rows will be skipped.")
        return valid
        
    def _apply_normalization_and_weights(self, X):
        if self.mean_ is not None and self.std_ is not None:
            n_int = len(self.mean_)
            X_int = (X[:, :n_int] - self.mean_) / self.std_
            
            if X.shape[1] > n_int:
                # If there are more channels than means, only normalize the first n_int channels
                # This will happen, e.g. when spatial features are included, since mean/std are
                # not computed for these.
                X = np.concatenate([X_int, X[:, n_int:]], axis=1)
            else:
                X = X_int

        if self.weights is not None:
            if X.shape[1] != len(self.weights):
                raise ValueError(
                    f"Feature dimension mismatch: X has {X.shape[1]} features, "
                    f"but weights has length {len(self.weights)}"
                )
            X = X * self.weights

        return X

    @staticmethod
    def move_up_labels(labels):
        return labels + 1

    @abstractmethod
    def _init_model(self):
        pass
