import logging

import numpy as np
import SimpleITK as sitk

from monai.data import MetaTensor as MonaiMetaTensor

import radiomics_cuda
from radiomics_cuda.feature_names import MAP_FEATURES, SHAPE_FEATURES, SHAPE2D_FEATURES

from rocqiomics.utils import tensor_to_sitk, geometries_match
from .engine_base_class import FeatureExtractionEngine

logger = logging.getLogger(__name__)

class RadiomicsCudaExtractor(FeatureExtractionEngine):
    def __init__(self, name="radiomics-cuda", voxel_based=False, **kwargs):
        super().__init__(name=name, voxel_based=voxel_based, **kwargs)

    def preprocess(self, image, mask, **kwargs):
        if isinstance(image, MonaiMetaTensor) and isinstance(mask, MonaiMetaTensor):
            return tensor_to_sitk(image), tensor_to_sitk(mask)
        if isinstance(image, sitk.Image) and isinstance(mask, sitk.Image):
            return image, mask
        else:
            raise TypeError

    def prepare_extractor(
        self,
        label=1,
        voxel_based_settings=None,
        feature_classes=None,
        features=None,
        filter_types=None,
        extraction_settings_yaml_filepath=None,
        bin_width=None,
        bin_count=None,
        force_2D=False,
        force_2D_dimension=0,
        **kwargs,
    ):
        if extraction_settings_yaml_filepath is not None:
            raise NotImplementedError("radiomics-cuda does not support Pyradiomics settings YAML files.")
        if filter_types is not None and set(filter_types) != {"Original"}:
            raise NotImplementedError(f"radiomics-cuda only supports the 'Original' filter type. Value provided: {filter_types}")

        self.label = label
        self.features = self._select_features(feature_classes, features)

        settings = {
            "force2D": force_2D,
            "force2Ddimension": force_2D_dimension,
        }
        # Same precedence as Pyradiomics: bin width, then bin count, then default bin width (25)
        if bin_width is not None:
            settings["binWidth"] = bin_width
        elif bin_count is not None:
            settings["binCount"] = bin_count

        self.init_value = 0.0
        if self.voxel_based:
            voxel_settings = dict(voxel_based_settings or {})
            self.init_value = voxel_settings.pop("initValue", 0.0)
            voxel_settings.pop("voxelBatch", None) # Batch size is chosen automatically by radiomics-cuda
            settings.update(voxel_settings)

        return settings

    def extract(self, image, mask, **kwargs):
        image, mask = self.preprocess(image, mask)

        # Numpy arrays (and everything below) are ordered as (z, y, x)
        image_arr = sitk.GetArrayFromImage(image)
        mask_arr = sitk.GetArrayFromImage(mask).astype(np.uint32) == self.label
        spacing = image.GetSpacing()[::-1]

        if not geometries_match(image, mask):
            raise ValueError("Image and mask do not have the same geometry")
        if not mask_arr.any():
            raise ValueError(f"Label ({self.label}) not present in mask")

        # Crop to ROI like Pyradiomics, with a margin of one kernel radius for feature maps
        margin = self.extractor.get("kernelRadius", 1) if self.voxel_based else 0
        roi = np.argwhere(mask_arr)
        lower = np.maximum(roi.min(axis=0) - margin, 0)
        upper = np.minimum(roi.max(axis=0) + 1 + margin, mask_arr.shape)
        crop = tuple(slice(l, u) for l, u in zip(lower, upper))
        image_arr, mask_arr = image_arr[crop], mask_arr[crop]

        features = self.features
        single_slice = self.extractor["force2D"] and mask_arr.shape[self.extractor["force2Ddimension"]] == 1
        if not single_slice and any(f.startswith("shape2D_") for f in features):
            logger.warning("Shape2D features skipped: they require force_2D=True and a single-slice ROI.")
            features = [f for f in features if not f.startswith("shape2D_")]
        if not features:
            return {}

        settings = {**self.extractor, "classes": tuple(dict.fromkeys(f.split("_")[0] for f in features))}

        if not self.voxel_based:
            results = radiomics_cuda.extract_features(image_arr, mask_arr, spacing, settings)
            return self.postprocess({f: results[f] for f in features})

        maps = radiomics_cuda.extract_feature_maps(image_arr, mask_arr, spacing, settings)
        origin = image.TransformIndexToPhysicalPoint([int(i) for i in lower[::-1]])
        return self.postprocess({f: self._map_to_sitk(maps[f], mask_arr, origin, image) for f in features})

    def postprocess(self, results):
        return {f"original_{k}": v for k, v in results.items()}

    def _map_to_sitk(self, feature_map, mask_arr, origin, image):
        # Cropped map placed at its position in the original image, same as Pyradiomics.
        # Rocqiomics then brings it to the full grid of the original image.
        if self.init_value != 0:
            feature_map = np.where(mask_arr, feature_map, self.init_value)
        out = sitk.GetImageFromArray(feature_map)
        out.SetOrigin(origin)
        out.SetSpacing(image.GetSpacing())
        out.SetDirection(image.GetDirection())
        return out

    def _select_features(self, feature_classes, features):
        available = MAP_FEATURES if self.voxel_based else SHAPE_FEATURES + SHAPE2D_FEATURES + MAP_FEATURES
        if feature_classes is not None:
            available = [f for f in available if f.split("_")[0] in feature_classes]
        if features is not None:
            # Features may be given as {feature_class}_{feature_name} or only {feature_name}
            available = [f for f in available if f in features or f.split("_")[-1] in features]
        return available
