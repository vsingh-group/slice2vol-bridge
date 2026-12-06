# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Streaming images and labels from datasets created with dataset_tool.py."""

import os
import threading

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class FixedADNIDataset2(Dataset):
    def __init__(self,
        path,              # Path to the H5 cache file
        resolution     = 256,    # Target resolution for slices
        max_size       = None,   # Artificially limit the size of the dataset
        use_labels     = True,   # Enable slice index as conditioning labels
        use_group      = False,   # Enable Group (MCI, CN, AD) as conditioning
        use_sex        = False,   # Enable Sex (F, M) as conditioning
        use_age        = False,   # Enable Age as conditioning
        xflip          = False,  # Artificially double the size of the dataset via x-flips
        random_seed    = 0,      # Random seed to use when applying max_size
    ):
        self._name = "FixedADNIDataset"
        self._resolution = resolution
        self._use_labels = use_labels
        self._use_group = use_group
        self._use_sex = use_sex
        self._use_age = use_age
        self._random_seed = random_seed
        self._xflip_enabled = xflip

        # Define group and sex categories
        self._group_categories = ['MCI', 'CN', 'AD']
        self._sex_categories = ['F', 'M']

        # Age bins (we'll treat each unique age as its own category)
        self._age_categories = list(range(55, 94))  # Ages 55-93 as provided

        # Configure dimensions of each part of the label
        # _slice_label_dim is set after reading the cache (depends on _max_slice_idx)
        self._slice_label_dim = 0  # placeholder, updated below after cache is read
        self._group_label_dim = len(self._group_categories) if use_group else 0
        self._sex_label_dim = len(self._sex_categories) if use_sex else 0
        self._age_label_dim = len(self._age_categories) if use_age else 0

        cache_file = path
        # Store absolute path to the cache file
        self._cache_file = os.path.abspath(cache_file)

        # Thread-local storage for file handles
        self._local = threading.local()

        # Validate cache file exists and is actually a file
        if not os.path.exists(self._cache_file):
            raise FileNotFoundError(f"Cache file not found: {self._cache_file}")

        if not os.path.isfile(self._cache_file):
            raise ValueError(f"Cache path exists but is not a file: {self._cache_file}")

        # Read metadata and slice mapping once during initialization
        try:
            print(f"Opening H5 file: {self._cache_file}")
            with h5py.File(self._cache_file, 'r') as f:
                # Get total number of volumes
                self._num_volumes = f['metadata'].attrs['total_volumes']
                print(f'Total volumes in cache: {self._num_volumes}')

                # Load the complete slice mapping (now a structured array)
                self._slice_map = f['slice_map'][:]
                print(f'Total slices in cache: {len(self._slice_map)}')

                # Store si_axis information for each volume if available
                self._volume_si_axis = {}
                for i in range(self._num_volumes):
                    vol_key = f'volumes/vol_{i}'
                    if vol_key in f:
                        self._volume_si_axis[i] = f[vol_key].attrs.get('si_axis', 2)  # Default to 2 if not found

                # Get the max slice index (informational only)
                if len(self._slice_map) > 0:
                    self._max_slice_idx = int(np.max(self._slice_map['slice_idx']))
                else:
                    self._max_slice_idx = 255
                print(f'Maximum slice index: {self._max_slice_idx}')

                # label_dim = full volume depth along the slice axis, read from metadata.
                # This is 256 for MGZ data and 2048 for superres data, regardless of
                # the valid-slice range (which may be smaller, e.g. 16-207 for MGZ).
                if use_labels:
                    meta = f['metadata'].attrs
                    output_shape = meta.get('output_shape', None)
                    si_axis = int(meta.get('si_axis', 2))
                    if output_shape is not None:
                        self._slice_label_dim = int(output_shape[si_axis])
                    else:
                        self._slice_label_dim = self._max_slice_idx + 1
                else:
                    self._slice_label_dim = 0
                print(f'Slice label dim: {self._slice_label_dim}')

                # Verify metadata fields exist in the slice_map
                self._has_group = 'Group' in self._slice_map.dtype.names
                self._has_sex = 'Sex' in self._slice_map.dtype.names
                self._has_age = 'Age' in self._slice_map.dtype.names

                if use_group and not self._has_group:
                    print("Warning: Group conditioning requested but 'Group' field not found in slice_map")
                if use_sex and not self._has_sex:
                    print("Warning: Sex conditioning requested but 'Sex' field not found in slice_map")
                if use_age and not self._has_age:
                    print("Warning: Age conditioning requested but 'Age' field not found in slice_map")

        except Exception as e:
            raise RuntimeError(f"Error initializing dataset from {self._cache_file}: {e}")

        # Create raw index array (all slices)
        self._raw_idx = np.arange(len(self._slice_map), dtype=np.int64)

        # Apply max_size if specified
        if (max_size is not None) and (self._raw_idx.size > max_size):
            seed = np.random.RandomState(random_seed)
            seed.shuffle(self._raw_idx)
            self._raw_idx = np.sort(self._raw_idx[:max_size])

        # Apply xflip if requested
        self._xflip = np.zeros(self._raw_idx.size, dtype=np.uint8)
        if xflip:
            self._raw_idx = np.tile(self._raw_idx, 2)
            self._xflip = np.concatenate([self._xflip, np.ones_like(self._xflip)])

        # Store raw shape information for interface compatibility
        self._raw_shape = [len(self._slice_map), 1, resolution, resolution]  # NCHW format

        print(f"Dataset initialized with {len(self._raw_idx)} items")

    def _get_h5_file(self):
        """Get worker-specific file handle with proper error handling"""
        if not hasattr(self._local, 'h5_file') or self._local.h5_file is None:
            try:
                self._local.h5_file = h5py.File(self._cache_file, 'r', swmr=True)
            except Exception as e:
                print(f"Error opening H5 file {self._cache_file}: {e}")
                self._local.h5_file = None
                raise
        return self._local.h5_file

    def _resize_to_resolution(self, tensor):
        """Ensure the tensor has the exact resolution we need"""
        # If already the right shape, return it
        if tensor.shape[1] == self._resolution and tensor.shape[2] == self._resolution:
            return tensor

        print("---------resizing slice-------------:")
        # Resize using center crop or padding
        C, H, W = tensor.shape

        # Create new tensor of the right size
        resized = torch.zeros((C, self._resolution, self._resolution), dtype=tensor.dtype)

        # Calculate source and destination regions
        src_h = min(H, self._resolution)
        src_w = min(W, self._resolution)

        # Calculate offsets for center crop/padding
        h_offset_src = max(0, (H - self._resolution) // 2)
        w_offset_src = max(0, (W - self._resolution) // 2)
        h_offset_dst = max(0, (self._resolution - H) // 2)
        w_offset_dst = max(0, (self._resolution - W) // 2)

        # Copy the data
        resized[:,
                h_offset_dst:h_offset_dst+src_h,
                w_offset_dst:w_offset_dst+src_w] = tensor[:,
                                                         h_offset_src:h_offset_src+src_h,
                                                         w_offset_src:w_offset_src+src_w]

        return resized

    def _load_slice(self, vol_idx, slice_idx):
        """Load a single slice with multiple fallback mechanisms and ensure correct size"""
        slice_data = None
        errors = []

        # Get the superior-inferior axis for this volume
        si_axis = self._volume_si_axis.get(vol_idx, 2)  # Default to 2 if not found

        # First try: Use thread-local file handle
        try:
            h5_file = self._get_h5_file()
            vol_data = h5_file[f'volumes/vol_{vol_idx}']

            # Extract the slice based on the superior-inferior axis
            if si_axis == 0 and slice_idx < vol_data.shape[0]:
                slice_data = vol_data[slice_idx, :, :][:]
            elif si_axis == 1 and slice_idx < vol_data.shape[1]:
                slice_data = vol_data[:, slice_idx, :][:]
            elif si_axis == 2 and slice_idx < vol_data.shape[2]:
                slice_data = vol_data[:, :, slice_idx][:]

        except Exception as e:
            errors.append(f"Method 1 (thread-local): {str(e)}")

        # Second try: Open new file handle
        if slice_data is None:
            try:
                with h5py.File(self._cache_file, 'r') as f:
                    vol_data = f[f'volumes/vol_{vol_idx}']

                    # Extract the slice based on the superior-inferior axis
                    if si_axis == 0 and slice_idx < vol_data.shape[0]:
                        slice_data = vol_data[slice_idx, :, :][:]
                    elif si_axis == 1 and slice_idx < vol_data.shape[1]:
                        slice_data = vol_data[:, slice_idx, :][:]
                    elif si_axis == 2 and slice_idx < vol_data.shape[2]:
                        slice_data = vol_data[:, :, slice_idx][:]
            except Exception as e:
                errors.append(f"Method 2 (new handle): {str(e)}")

        # Fallback: Create dummy slice
        if slice_data is None:
            slice_data = np.zeros((self._resolution, self._resolution), dtype=np.float32)

        # Convert to tensor and add channel dimension
        if isinstance(slice_data, np.ndarray):
            # Make a copy to ensure contiguous memory
            slice_data = slice_data.copy()

            # Handle NaN or inf values
            if np.isnan(slice_data).any() or np.isinf(slice_data).any():
                slice_data = np.nan_to_num(slice_data, nan=0.0, posinf=1.0, neginf=-1.0)

            # Ensure values are in range [-1, 1]
            if slice_data.min() < -1 or slice_data.max() > 1:
                slice_data = np.clip(slice_data, -1, 1)

            slice_tensor = torch.from_numpy(slice_data).unsqueeze(0)  # -> [1, H, W]
        else:
            # Already a tensor (shouldn't happen but just in case)
            slice_tensor = slice_data.unsqueeze(0) if slice_data.dim() == 2 else slice_data

        # Ensure tensor has the correct shape
        slice_tensor = self._resize_to_resolution(slice_tensor)

        return slice_tensor

    def __len__(self):
        return len(self._raw_idx)

    def __getitem__(self, idx):
        # Get the raw index
        raw_idx = self._raw_idx[idx]

        # Get the volume and slice indices from the structured array
        record = self._slice_map[raw_idx]
        vol_idx = record['vol_idx']
        slice_idx = record['slice_idx']

        # Load the slice
        image = self._load_slice(vol_idx, slice_idx)

        # Apply horizontal flip if needed
        if self._xflip[idx]:
            image = torch.flip(image, dims=[2])

        # Generate label
        label = self.get_label(idx)

        return image, label

    def get_label(self, idx):
        """
        Get one-hot encoded label for the slice, including Group, Sex, and Age information.
        Returns a concatenated vector of all enabled label components.
        """
        raw_idx = self._raw_idx[idx]
        record = self._slice_map[raw_idx]
        total_label_dim = self.label_dim

        if total_label_dim == 0:
            return np.zeros(0, dtype=np.float32)

        # Initialize the full label vector
        label = np.zeros(total_label_dim, dtype=np.float32)
        current_pos = 0

        # 1. Add slice position one-hot encoding if enabled
        if self._use_labels:
            slice_idx = int(record['slice_idx'])
            slice_idx = max(0, min(slice_idx, self._slice_label_dim - 1))
            label[slice_idx] = 1
            current_pos += self._slice_label_dim

        # 2. Add Group one-hot encoding if enabled
        if self._use_group and self._has_group:
            group = record['Group'].decode()
            if group is not None and group in self._group_categories:
                group_idx = self._group_categories.index(group)
                label[current_pos + group_idx] = 1
            current_pos += self._group_label_dim

        # 3. Add Sex one-hot encoding if enabled
        if self._use_sex and self._has_sex:
            sex = record['Sex'].decode()
            if sex is not None and sex in self._sex_categories:
                sex_idx = self._sex_categories.index(sex)
                label[current_pos + sex_idx] = 1
            current_pos += self._sex_label_dim

        # 4. Add Age one-hot encoding if enabled
        if self._use_age and self._has_age:
            age = record['Age']
            if age is not None and isinstance(age, (int, float, np.integer, np.floating)):
                # Find the closest age category
                age = int(age)
                if age in self._age_categories:
                    age_idx = self._age_categories.index(age)
                    label[current_pos + age_idx] = 1
                elif age < self._age_categories[0]:
                    # If age is below our minimum, use the first category
                    label[current_pos] = 1
                elif age > self._age_categories[-1]:
                    # If age is above our maximum, use the last category
                    label[current_pos + len(self._age_categories) - 1] = 1

        return label

    @property
    def label_dim(self):
        """Total dimension of the label vector (sum of all enabled label components)"""
        return self._slice_label_dim + self._group_label_dim + self._sex_label_dim + self._age_label_dim

    @property
    def name(self):
        return self._name

    @property
    def image_shape(self):
        return list(self._raw_shape[1:])

    @property
    def num_channels(self):
        assert len(self.image_shape) == 3  # CHW
        return self.image_shape[0]

    @property
    def resolution(self):
        assert len(self.image_shape) == 3  # CHW
        assert self.image_shape[1] == self.image_shape[2]
        return self.image_shape[1]

    @property
    def label_shape(self):
        """Returns the shape of the full label vector"""
        dim = self.label_dim
        return [dim] if dim > 0 else [0]

    def close(self):
        """Clean up resources"""
        if hasattr(self, '_local') and hasattr(self._local, 'h5_file') and self._local.h5_file is not None:
            try:
                self._local.h5_file.close()
            except Exception as e:
                print(f"Error closing H5 file: {e}")
            self._local.h5_file = None

    def __getstate__(self):
        """Custom state for pickling (exclude thread-local and file handles)"""
        state = self.__dict__.copy()
        if '_local' in state:
            del state['_local']
        return state

    def __setstate__(self, state):
        """Restore state after unpickling"""
        self.__dict__.update(state)
        self._local = threading.local()

    @property
    def has_labels(self):
        return any(x != 0 for x in self.label_shape)

    @property
    def has_onehot_labels(self):
        return False  # We're always using float32 for labels
