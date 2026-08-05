import os
import numpy as np
import rasterio
import torch
import torch.nn.functional as F

from torch.utils.data import Dataset


class FloodDataset(Dataset):

    def __init__(self, data_dir):
        self.data_dir = data_dir

        # Sentinel-1 SAR images
        image_files = sorted(
            f for f in os.listdir(data_dir)
            if f.endswith("_S1Hand_S1.tif")
        )

        # Flood masks
        mask_files = sorted(
            f for f in os.listdir(data_dir)
            if f.endswith("_CLASS.tif")
        )

        # Match images and masks using common IDs
        image_dict = {
            f.replace("_S1Hand_S1.tif", ""): f
            for f in image_files
        }

        mask_dict = {
            f.replace("_CLASS.tif", ""): f
            for f in mask_files
        }

        common_ids = sorted(
            set(image_dict.keys()) &
            set(mask_dict.keys())
        )

        self.image_files = [image_dict[i] for i in common_ids]
        self.mask_files = [mask_dict[i] for i in common_ids]

        print(f"Loaded {len(self.image_files)} image-mask pairs.")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):

        image_name = self.image_files[idx]
        mask_name = self.mask_files[idx]

        image_path = os.path.join(self.data_dir, image_name)
        mask_path = os.path.join(self.data_dir, mask_name)

        # Read Sentinel-1 SAR image
        with rasterio.open(image_path) as src:
            image = src.read().astype(np.float32)

        # Read flood mask
        with rasterio.open(mask_path) as src:
            mask = src.read(1).astype(np.uint8)

        # Replace NaN values
        image = np.nan_to_num(image, nan=0.0)

        # Convert NumPy arrays to PyTorch tensors
        image = torch.from_numpy(image)
        mask = torch.from_numpy(mask)

        # Resize image (2, H, W) -> (2, 256, 256)
        image = F.interpolate(
            image.unsqueeze(0),
            size=(256, 256),
            mode="bilinear",
            align_corners=False
        ).squeeze(0)

        # Resize mask (H, W) -> (256, 256)
        mask = F.interpolate(
            mask.unsqueeze(0).unsqueeze(0).float(),
            size=(256, 256),
            mode="nearest"
        ).squeeze(0).squeeze(0).long()

        return image, mask