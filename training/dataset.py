import os
import numpy as np
import rasterio

from torch.utils.data import Dataset

class FloodDataset(Dataset):

    def __init__(self, image_dir, mask_dir):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_files = sorted(os.listdir(self.image_dir))
        self.mask_files = sorted(os.listdir(self.mask_dir))
        

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_name = self.image_files[idx]
        mask_name = self.mask_files[idx]

        image_path = os.path.join(self.image_dir, image_name)
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        with rasterio.open(image_path) as src:
            image = src.read()

        with rasterio.open(mask_path) as src:
            mask = src.read(1)
            
        image = np.nan_to_num(image, nan=0.0)

        return image, mask