import numpy as np
from .clustering_algorithm_base import VoxelClusteringAlgorithm

class KMeansClustering(VoxelClusteringAlgorithm):
    def __init__(self, n_clusters, mean_=None, std_=None, batch_size=100, weights=None, random_seed=None, **kwargs):
        super().__init__(n_clusters, mean_=mean_, std_=std_, weights=weights)
        self.batch_size = batch_size
        self.kwargs = kwargs if random_seed is None else {'random_state': random_seed, **kwargs}

    def _init_model(self):
        from sklearn.cluster import MiniBatchKMeans
        self.model = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            batch_size=self.batch_size,
            **self.kwargs
        )

class GMMClustering(VoxelClusteringAlgorithm):
    def __init__(self, n_clusters, mean_=None, std_=None, batch_size=100, weights=None, covariance_type='full', random_seed=None, **kwargs): 
        super().__init__(n_clusters, mean_=mean_, std_=std_, weights=weights)
        self.covariance_type = covariance_type
        self.kwargs = kwargs if random_seed is None else {'random_state': random_seed, **kwargs}

    def _init_model(self):
        from sklearn.mixture import GaussianMixture
        self.model = GaussianMixture(
            n_components=self.n_clusters,
            covariance_type=self.covariance_type,
            **self.kwargs
        )

    def fit_partial(self):
        raise NotImplementedError(
            "GMM does not implement fit_partial. "
            "It must be trained on the full dataset at once, not in batches. "
            "Either increase batch size to cover the whole dataset (if your memory can take it) "
            "or use a smaller dataset."
        )

    def predict_proba(self, image_4d, mask=None):
        voxels, shape, mask_flat = self._prepare_single(image_4d, mask=mask)
        output = np.full(voxels.shape[0], np.nan)
        if mask_flat is None:
            labels = self.model.predict_proba(voxels)
            return labels.reshape(shape)
        labels = self.model.predict_proba(voxels[mask_flat])
        output[mask_flat] = labels
        return output.reshape(shape)
    
class BirchClustering(VoxelClusteringAlgorithm):
    def __init__(self, n_clusters, mean_=None, std_=None, batch_size=100, weights=None, random_seed=None, **kwargs):
        super().__init__(n_clusters, mean_=mean_, std_=std_, weights=weights)
        self.kwargs = kwargs # Birch has no random steps, so random_seed is not needed

    def _init_model(self):
        from sklearn.cluster import Birch
        self.model = Birch(
            n_clusters=self.n_clusters,
            **self.kwargs
        )

class FuzzyCMeansClustering(VoxelClusteringAlgorithm):
    def __init__(self, n_clusters, mean_=None, std_=None,
                 batch_size=100, weights=None,
                 m=2, error=0.005, maxiter=10000,
                 random_seed=None,
                 **kwargs):
        try:
            import skfuzzy # Not stored in self: modules cannot be pickled when saving the model

            self.centroids = None
            self.m = m
            self.error = error
            self.maxiter = maxiter

            """
            Scikit-fuzzy implements Fuzzy C Means algorithm as fit and predict functions
            (skfuzzy.cmeans and skfuzzy.cmeans_predicts), not as a class.
            We thus leave model as None and implement fit and predict by wrapping over
            these functions.
            """
            self.model = None 

        except ImportError:
            raise ImportError(
                "FuzzyCMeans clustering requires the scikit-fuzzy package. "
                "Please install this package or choose another algorithm. "
                )
        except Exception as e:
            raise(e)
        
        super().__init__(n_clusters, mean_=mean_, std_=std_, weights=weights)
        self.kwargs = kwargs if random_seed is None else {'seed': random_seed, **kwargs}

    def _init_model(self):
        self.model = None 
        self.centroids = None
        
    def get_labels_from_probs(self, u):
        return np.argmax(u, axis=0)
    
    def fit(self, X):
        X = X[self._valid_rows(X)]
        if len(X) == 0:
            raise ValueError("No rows without NaNs to fit.")
        X = self._apply_normalization_and_weights(X)
        import skfuzzy
        cntr, u, u0, d, jm, p, fpc = skfuzzy.cmeans(
            data=X.T, 
            c=self.n_clusters,
            m=self.m,
            error=self.error,
            maxiter=self.maxiter,
            **self.kwargs
        )
        self.centroids = cntr
        self.set_label_permutation(self._count_labels(X))
        return cntr, u, u0, d, jm, p, fpc

    def _predict_labels(self, X):
        import skfuzzy
        u, u0, d, jm, p, fpc = skfuzzy.cmeans_predict(
            test_data=X.T,
            cntr_trained=self.centroids,
            m=self.m,
            error=self.error,
            maxiter=self.maxiter,
            seed=self.kwargs.get('seed')
        )
        return self.get_labels_from_probs(u)

    def fit_partial(self):
        raise NotImplementedError(
            "FuzzyCMeans does not implement fit_partial. "
            "It must be trained on the full dataset at once, not in batches. "
            "Either increase batch size to cover the whole dataset (if your memory can take it) "
            "or use a smaller dataset."
        )
