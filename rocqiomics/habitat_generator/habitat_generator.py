import os
import logging
import pickle
import warnings
import sys

import numpy as np
import SimpleITK as sitk
from rocqiomics.utils import (
    resample_to_target_image,
    extract_geometry_info,
    set_geometry_info,
    geometries_match
)

from .clustering_algorithms import (
    KMeansClustering,
    GMMClustering,
    BirchClustering,
    FuzzyCMeansClustering
)

class HabitatGenerator:
    _ALGORITHM_REGISTRY = {
        "km" : KMeansClustering,
        "kmeans": KMeansClustering,
        "gmm": GMMClustering,
        "gaussian_mixture": GMMClustering,
        "birch" : BirchClustering,
        "fuzzy" : FuzzyCMeansClustering,
        "cmeans" : FuzzyCMeansClustering,
        "fuzzy_c_means" : FuzzyCMeansClustering
    }
    STATE_FIELDS = [
            "channels",
            "batch_size",
            "normalize",
            "mean_",
            "std_",
            "min_",
            "max_",
            "algorithm_name",
            "algorithm_kwargs",
            "n_clusters",
            "algorithm",
            "include_spatial_features",
            "channel_weights",
            "spatial_weights",
            "weights",
            "fitted",
            "bic",
            "random_seed"
        ]

    def __init__(self,
                 channels,
                 algorithm,
                 n_clusters=4,
                 batch_size=50,
                 normalize=True,
                 include_spatial_features=False,
                 channel_weights=None,
                 spatial_weights=None,
                 logging_level=None,
                 random_seed=None,
                 **algorithm_kwargs
                 ):
        self.channels = self._prepare_channels(channels)
        self.batch_size = batch_size
        self.normalize = normalize
        self.algorithm_name = algorithm
        self.algorithm_kwargs = algorithm_kwargs
        self.n_clusters = n_clusters
        self.random_seed = random_seed

        # Computed later
        self.mean_ = None
        self.std_ = None 
        self.min_ = None
        self.max_ = None

        self.logging_level = logging_level or logging.INFO
        self.logger = self._set_logger()

        self.include_spatial_features = include_spatial_features
        self.channel_weights = channel_weights
        self.spatial_weights = spatial_weights
        self.weights = None # Prepared later

        self.algorithm = None # Prepared later
        self.fitted = False
        self.bic = None

        self._coord_cache = {} # Avoid recomputing coord meshgrid when including spatial features

    def fit(self, data):
        if isinstance(data[0], np.ndarray):
            data = [{
                'image' : d,
                'mask' : np.ones(d.shape[:3])
            } for d in data]

        if self.normalize:
            self._compute_stats(data)

        self.algorithm = self._prepare_algorithm() 
        self.fitted = False

        self.logger.info('Starting fit.')

        n_batches = 0
        for i, X in enumerate(self._iter_X(data)):
            n_batches += 1
            if i == 0:
                self.algorithm.fit(X)
                self.fitted = True

                if getattr(self.algorithm.model, "bic", None) is not None:
                    try:
                        # Use the same rows and scaling that the model was fitted on
                        X_fit = X[~np.isnan(X).any(axis=1)]
                        X_fit = self.algorithm._apply_normalization_and_weights(X_fit)
                        self.bic = self.algorithm.model.bic(X_fit)
                    except Exception:
                        print("BIC computation failed.")
            else:
                self.algorithm.partial_fit(X)

        if not self.fitted:
            raise ValueError("No valid data for fitting.")

        # Labels are sorted by number of training voxels. algorithm.fit does this for the first batch;
        # with more batches, all training voxels must be counted again with the final model.
        if n_batches > 1:
            self.algorithm.set_label_permutation(sum(self.algorithm.count_labels(X) for X in self._iter_X(data)))
        
        self.logger.info('Fit done.')

        return self
    
    def predict(self, data, return_as_sitk_image=True):
        if isinstance(data[0], np.ndarray):
            data = [{
                'image' : d,
                'mask' : np.ones(d.shape[:3])
            } for d in data]

        outputs = []

        for dd in data:
            img, mask, geometry_info = self._load_image_as_numpy(dd)
            img = self._select_channels(img)
            mask = self._prepare_mask(mask, img)

            vox, mask_flat = self._prepare_feature_vector(img, mask, geometry_info=geometry_info)

            labels = np.full(mask.shape, 0)
            if vox.size > 0:
                pred_flat = self.algorithm.predict(vox)
                labels_flat = labels.reshape(-1)
                labels_flat[mask_flat] = pred_flat
                labels = labels_flat.reshape(mask.shape).astype(int)

            if return_as_sitk_image:
                labels = sitk.GetImageFromArray(labels)
                labels = set_geometry_info(labels, geometry_info)

            outputs.append(labels)
                
        return outputs

    def fit_predict(self, data, return_as_sitk_image=True):
        self.fit(data)
        return self.predict(data, return_as_sitk_image=return_as_sitk_image)
    
    def prepare_state_for_saving(self):
        if self.algorithm is None:
            raise ValueError("Cannot save an unfitted model (algorithm is None).")
        return {key: getattr(self, key) for key in self.STATE_FIELDS}
    
    def save(self, filepath):
        state = self.prepare_state_for_saving()
        with open(filepath, "wb") as f:
            pickle.dump(state, f)
        
    @classmethod
    def load_from_state(cls, state):
        obj = cls(
            channels=state.get('channels'),
            algorithm=state.get('algorithm'),
        )
        for field in cls.STATE_FIELDS:
            setattr(obj, field, state.get(field))
        return obj
    
    @classmethod
    def load(cls, filepath):
        with open(filepath, "rb") as f:
            state = pickle.load(f)
        return cls.load_from_state(state)
    
    def _load_image_as_sitk(self, dd):
        if 'image' not in dd:
            raise ValueError(f'Data dict missing image key: {dd}')
        
        image = dd['image']
        geometry_info = {}

        if isinstance(image, np.ndarray):
            image = sitk.GetImageFromArray(image)
        if isinstance(image, str):
            image = sitk.ReadImage(image)
        
        if isinstance(image, sitk.Image):
            geometry_info = extract_geometry_info(image)

        mask = dd['mask'] if 'mask' in dd else self.full_mask_from_image(image)

        if isinstance(mask, str):
            if os.path.exists(mask):
                mask = sitk.ReadImage(mask)
            else:
                self.logger.warning(f"Mask at path {mask} not found. Defaulting to whole-image mask.")
                mask = self.full_mask_from_image(image)
        elif isinstance(mask, np.ndarray):
            mask = sitk.GetImageFromArray(mask)

        # Check if image and mask geometries match; resample mask to image geometry if not.
        if not geometries_match(image, mask):
            try:
                g1 = extract_geometry_info(mask)
                mask = resample_to_target_image(mask, image, is_mask=True)
                g2 = extract_geometry_info(mask)

                sz1 = g1['size']
                sz2 = g2['size']
                sp1 = tuple(round(x, 3) for x in g1['spacing'])
                sp2 = tuple(round(x, 3) for x in g2['spacing'])

                self.logger.info(f'Mask was resampled to image geometry. '
                                 f'Size: {sz1} -> {sz2}. '
                                 f'Spacing: {sp1} -> {sp2}. '
                                 )
            except Exception as e:
                raise ValueError(f'Mask could not be resampled to image space. Exception: {e}')
  
        return image, mask, geometry_info
    
    def _load_image_as_numpy(self, dd):
        image, mask, geometry_info = self._load_image_as_sitk(dd)
        
        image = sitk.GetArrayFromImage(image)
        mask = sitk.GetArrayFromImage(mask)
  
        return image, mask, geometry_info

    def _prepare_channels(self, channels):
        if isinstance(channels, list):
            return {name: idx for idx, name in enumerate(channels)}
        elif isinstance(channels, dict):
            for k, v in channels.items():
                if not isinstance(v, int):
                    raise ValueError
            return channels
        else:
            raise TypeError

    def _select_channels(self, image_4d):
        indices = list(self.channels.values())
        if image_4d.shape[-1] <= max(indices):
            raise ValueError
        return image_4d[..., indices]

    def _prepare_mask(self, mask, image_4d):
        if mask is None:
            return np.ones(image_4d.shape[:3], dtype=bool)
        if mask.ndim == 4:
            mask = mask[..., 0]
        if mask.shape != image_4d.shape[:3]:
            raise ValueError(f"Mask and image spatial dimensions don't match. " 
                             f"Mask: {mask.shape}, Image: {image_4d.shape}")
        return mask
    
    def _prepare_feature_vector(self, image_4d, mask, geometry_info=None):
        if mask is None:
            mask = np.ones(image_4d.shape[:3])
            
        vox = image_4d.reshape(-1, image_4d.shape[-1])
        mask_flat = mask.reshape(-1).astype(bool)
        vox = vox[mask_flat]

        if self.include_spatial_features:
            vox = self._append_spatial_features(
                vox, mask_flat, image_4d.shape, geometry_info
            )

        return vox, mask_flat

    def _prepare_weights(self):
        weights = []

        if self.channel_weights is None:
            weights.extend([1.0] * len(self.channels))
        else:
            if len(self.channel_weights) != len(self.channels):
                raise ValueError(
                    f"channel_weights must match number of channels. "
                    f"channel_weights={self.channel_weights} | channels={self.channels}"
                )
            weights.extend(map(float, self.channel_weights))

        if self.include_spatial_features:
            if self.spatial_weights is None:
                self.logger.warn('Spatial features included, but spatial_weights not provided. Defaulting to equal 1.0 for all')
                spatial_weights = [1.0, 1.0, 1.0]
            else:
                if len(self.spatial_weights) != 3:
                    raise ValueError("spatial_weights must have length 3")
                spatial_weights = list(map(float, self.spatial_weights))

            weights.extend(spatial_weights)

        return np.array(weights, dtype=float)

    def _append_spatial_features(self, vox, mask_flat, img_shape, geometry_info=None):
        key = img_shape[:3]
        
        if geometry_info is not None:
            spacing = np.array(geometry_info.get('spacing', (1.0, 1.0, 1.0)))
            key = (img_shape[0], img_shape[1], img_shape[2], tuple(spacing))
        else:
            spacing = None

        if key not in self._coord_cache:
            coords = np.stack(
                np.meshgrid(
                    np.arange(img_shape[0]),
                    np.arange(img_shape[1]),
                    np.arange(img_shape[2]),
                    indexing="ij"
                ),
                axis=-1
            ).reshape(-1, 3)

            if spacing is not None:
                coords = coords * spacing

            if spacing is not None:
                norm = np.array(img_shape[:3]) * spacing
            else:
                norm = np.array(img_shape[:3])

            coords = coords / norm

            self._coord_cache[key] = coords
        else:
            coords = self._coord_cache[key]

        coords = coords[mask_flat]

        return np.concatenate([vox, coords], axis=1)

    def _prepare_algorithm(self):
        self.weights = self._prepare_weights()
        key = self.algorithm_name.lower()
        algo_class = self._ALGORITHM_REGISTRY[key]
        return algo_class(
            n_clusters=self.n_clusters,
            mean_=self.mean_,
            std_=self.std_,
            batch_size=self.batch_size,
            weights=self.weights,
            random_seed=self.random_seed,
            **self.algorithm_kwargs
        )

    def _prepare_X_list(self, images, masks, geometry_infos=None):
        X_list = []
        for img, mask, geom in zip(images, masks, geometry_infos):
            vox, _ = self._prepare_feature_vector(img, mask, geom)
            if vox.size > 0:
                X_list.append(vox)
        return X_list

    def _iter_X(self, data):
        # Yields the voxels of each batch of images as one array, skipping batches without voxels
        for batch in self._iter_batches(data):
            images = []
            masks = []
            geometry_infos = []

            for dd in batch:
                img, mask, geometry_info = self._load_image_as_numpy(dd)
                img = self._select_channels(img)
                mask = self._prepare_mask(mask, img)
                images.append(img)
                masks.append(mask)
                geometry_infos.append(geometry_info)

            X_list = self._prepare_X_list(images, masks, geometry_infos)
            if len(X_list) > 0:
                yield np.vstack(X_list)

    def _iter_batches(self, items):
        for k in range(0, len(items), self.batch_size):
            yield items[k:k + self.batch_size]
    
    def _compute_stats(self, data):
        self.logger.info('Computing dataset mean, std, min, max.')

        total_sum = None
        total_sq = None
        total_n = 0

        global_min = None
        global_max = None

        for batch in self._iter_batches(data):
            for dd in batch:
                img, mask, _ = self._load_image_as_numpy(dd)

                img = self._select_channels(img)
                mask = self._prepare_mask(mask, img)

                vox = img.reshape(-1, img.shape[-1])
                mask_flat = mask.reshape(-1).astype(bool)
                vox = vox[mask_flat]
                vox = vox[~np.isnan(vox).any(axis=1)] # Rows with NaNs are not used for fitting

                if vox.size == 0:
                    continue

                if total_sum is None:
                    total_sum = vox.sum(axis=0, dtype=np.float64)
                    total_sq = (vox ** 2).sum(axis=0, dtype=np.float64)

                    global_min = vox.min(axis=0)
                    global_max = vox.max(axis=0)
                else:
                    total_sum += vox.sum(axis=0, dtype=np.float64)
                    total_sq += (vox ** 2).sum(axis=0, dtype=np.float64)

                    global_min = np.minimum(global_min, vox.min(axis=0))
                    global_max = np.maximum(global_max, vox.max(axis=0))

                total_n += vox.shape[0]

        if total_n == 0:
            raise ValueError("No valid voxels found.")

        self.min_ = global_min
        self.max_ = global_max

        self.mean_ = total_sum / total_n

        var = total_sq / total_n - self.mean_ ** 2
        var = np.maximum(var, 0)

        self.std_ = np.sqrt(var)
        self.std_[self.std_ < 1e-8] = 1.0
    
    def _set_logger(self):
        name = str(__package__)
        name = name.split('.')[-1] if '.' in name else name

        logger_obj = logging.getLogger(name)
        logger_obj.handlers.clear()
        logger_obj.setLevel(self.logging_level)
        logger_obj.propagate = False
        console_handler = logging.StreamHandler(stream=sys.stdout)
        console_handler.setLevel(self.logging_level)
        formatter = logging.Formatter("%(name)s %(levelname)s:\t %(message)s")
        console_handler.setFormatter(formatter)
        logger_obj.addHandler(console_handler)
        logging.getLogger("py.warnings").setLevel(logging.ERROR)
        return logger_obj

    @staticmethod
    def full_mask_from_image(image):
        mask = sitk.Image(image.GetSize(), sitk.sitkUInt8)
        mask = sitk.Add(mask, 1)
        mask.CopyInformation(image)
        return mask

    def __str__(self):
        attrs = [
            "channels",
            "batch_size",
            "normalize",
            "algorithm_name",
            "mean_",
            "std_",
            "min_",
            "max_",
            "fitted",
            "algorithm"
        ]
        lines = [f"{attr}: {getattr(self, attr)}" for attr in attrs]
        return "\n".join(lines)