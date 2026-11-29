"""
Medical Dataset Loader and Preprocessing Pipeline.
Supports standard folder classification hierarchies, CSV manifests, and medical augmentations.
"""

import os
from typing import List, Optional, Tuple
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from vision.detector import MEDICAL_CONDITIONS


def get_medical_transforms(is_train: bool = True):
    """Data augmentations specialized for radiological scans."""
    if is_train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


class MedicalDataset(Dataset):
    """
    Medical Image Dataset loader supporting directory structure:
    root_dir/
      Normal/
      Pneumonia/
      Cardiomegaly/
      ...
    """
    def __init__(self, root_dir: str, transform=None, classes: Optional[List[str]] = None):
        self.root_dir = root_dir
        self.classes = classes or MEDICAL_CONDITIONS
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.transform = transform or get_medical_transforms(is_train=False)
        self.samples: List[Tuple[str, int]] = []

        self._scan_dataset()

    def _scan_dataset(self):
        if not os.path.exists(self.root_dir):
            return

        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

        # Scan folder for class subdirectories
        for entry in os.scandir(self.root_dir):
            if entry.is_dir():
                folder_name = entry.name
                # Find matching target class
                target_idx = None
                for cls_name, idx in self.class_to_idx.items():
                    # Fuzzy match folder name to condition
                    clean_folder = folder_name.lower().replace("_", " ").replace("-", " ")
                    clean_cls = cls_name.lower().split("/")[0].split("(")[0].strip()
                    if clean_cls in clean_folder or clean_folder in clean_cls:
                        target_idx = idx
                        break

                if target_idx is not None:
                    for img_file in os.scandir(entry.path):
                        if img_file.is_file() and os.path.splitext(img_file.name)[1].lower() in valid_exts:
                            self.samples.append((img_file.path, target_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
