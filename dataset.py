import os
import glob
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    class Dataset: pass

class GeoglyphDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.image_paths = sorted(glob.glob(os.path.join(data_dir, "*_img.npy")))
        self.mask_paths = sorted(glob.glob(os.path.join(data_dir, "*_mask.npy")))
        
        # Verify alignment
        assert len(self.image_paths) == len(self.mask_paths), "Mismatch between images and masks"
        
        # Default strong augmentation pipeline if none provided
        if transform is None:
            self.transform = A.Compose([
                A.RandomRotate90(p=0.5),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.ElasticTransform(p=0.5, alpha=120, sigma=120 * 0.05, alpha_affine=120 * 0.03),
                A.GridDistortion(p=0.5),
                # Normalize each channel independently roughly to 0-1 or standard normal
                # Since we don't have global stats, we'll assume the input is roughly 0-1 or apply instance norm
                # For safety in this template, we disable aggressive normalization hardcoding
                # and rely on the model or batch norm. 
                # Ideally: A.Normalize(mean=..., std=...)
                ToTensorV2()
            ])
        else:
            self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load data
        img = np.load(self.image_paths[idx]) # [C, H, W]
        mask = np.load(self.mask_paths[idx]) # [H, W] or [1, H, W]
        
        # Transpose to [H, W, C] for Albumentations
        img = np.transpose(img, (1, 2, 0))
        
        # Ensure mask is [H, W]
        if mask.ndim == 3:
            mask = mask.squeeze(0)
            
        # Apply augmentations
        augmented = self.transform(image=img, mask=mask)
        img_tensor = augmented['image']
        mask_tensor = augmented['mask']
        
        # Mask needs to be float for BCE/Dice usually, or long for CE
        # We'll use float for Dice
        mask_tensor = mask_tensor.unsqueeze(0).float()
        
        return img_tensor, mask_tensor
