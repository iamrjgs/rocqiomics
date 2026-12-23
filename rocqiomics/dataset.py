import copy
import time

import numpy as np
import monai
from monai.transforms import Compose, Randomizable

class AugmentedDataset(monai.data.Dataset):
    """
    Dataset that decouples loading and augmentations from preprocessing transforms.
    
    In the standard monai.data.Dataset, preprocessing and augmentation are typically
    achieved by combining preprocessing and augmentation transforms into a single Compose
    object fed to the `transforms` keyword. While this increases the diversity of the dataset,
    it doesn't increase its size; original images are replaced by the augmented copy.

    This class preserves the original images while also generating augmented copies, thereby
    increasing both the diversity and size of the dataset.

    In this class:
    
    1) Augmentation transforms increase the size of the dataset.
       For each augmentation transform, a new, transformed copy of each image is added 
       to the dataset. Augmentation transforms are applied prior to preprocessing transforms.
    
    2) Preprocessing transforms are applied to all images, both the originals and augmented copies.
       They do not generate any additional images.

    To recover standard monai.data.Dataset behavior, simply leave augmentations list empty,
    set load_transform as the loading transform and put all other transforms in preprocessing.

    If random_seed is set, random transforms are seeded separately for each image and augmented copy,
    so each copy is reproducible but still gets its own random perturbation.
    """

    def __init__(self, data, load_transform, preprocessing=None, augmentations=None, cache_limit=1, random_seed=None):
        self.data = data
        self.load_transform = load_transform
        self.preprocessing = preprocessing
        self.augmentations = augmentations if augmentations is not None else []
        self.num_augmentations = len(self.augmentations)
        self.cached_data = {}
        self.cache_limit = cache_limit
        self.random_seed = random_seed
    
    def __len__(self):
        return len(self.data) * (self.num_augmentations + 1)

    def __getitem__(self, idx):
        image_index = idx // (self.num_augmentations + 1)
        aug_index = idx % (self.num_augmentations + 1)

        # Load image/mask (either from disk or cache)
        if image_index in self.cached_data:
            base_data = self.cached_data[image_index]
        else:
            self._seed_transform(self.load_transform, image_index, 0)
            base_data = self.load_transform(self.data[image_index])
            self._update_cached_data(image_index, base_data)
        
        # Copy to avoid downstream effects
        loaded_data = copy.deepcopy(base_data)
 
        # Add metadata
        if isinstance(loaded_data, dict):
            metadata = dict(loaded_data.get('metadata', {}))
            metadata['augmentation'] = aug_index
           
            original_entry = self.data[image_index]

            if isinstance(original_entry, dict):
                # Add image_path and mask_path entries to metadata
                for key, value in original_entry.items():
                    if 'image' in key or 'mask' in key:
                        metadata[f"{key}_path"] = value

            loaded_data['metadata'] = metadata
        
        # Define and apply transforms based on preprocessing and augmentation fields
        transforms = []

        if aug_index > 0:
            transforms.append(self.augmentations[aug_index - 1])

        if self.preprocessing is not None:
            transforms.append(self.preprocessing)

        if transforms:
            # Compose re-seeds its transforms when created, so the seed must be set afterwards
            transform = Compose(transforms)
            self._seed_transform(transform, image_index, aug_index)
            loaded_data = transform(loaded_data)

        return loaded_data

    def _seed_transform(self, transform, image_index, aug_index):
        if self.random_seed is not None and isinstance(transform, Randomizable):
            seed = np.random.SeedSequence([self.random_seed, image_index, aug_index]).generate_state(1)[0]
            transform.set_random_state(seed=int(seed))

    def _update_cached_data(self, image_index, loaded_data):
        if len(self.cached_data) >= self.cache_limit:
            first_key = next(iter(self.cached_data))
            del self.cached_data[first_key]

        self.cached_data[image_index] = loaded_data
        

class TimedAugmentedDataset(AugmentedDataset):
    """
    Wraps AugmentedDataset and returns the sample together with the
    time taken to load/process it.

    Returns
    -------
    (data, elapsed_time)
        data: output of AugmentedDataset.__getitem__()
        elapsed_time: time in seconds spent inside __getitem__
    """
    def __getitem__(self, idx):
        start = time.perf_counter()
        data = super().__getitem__(idx)
        elapsed = time.perf_counter() - start
        return data, elapsed