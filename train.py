"""
MedVision Training and Fine-Tuning Pipeline.
Trains or fine-tunes the PyTorch anomaly classifier on medical X-ray datasets.
"""

import argparse
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import models

from data.dataset_loader import MedicalDataset, get_medical_transforms
from vision.detector import MEDICAL_CONDITIONS, MedVisionDetector


def train_model(
    data_dir: str = "data/train_dataset",
    epochs: int = 5,
    batch_size: int = 4,
    lr: float = 1e-4,
    save_path: str = "vision/weights/medical_anomaly_model.pt",
    eval_split: float = 0.2
):
    print("=" * 60)
    print("🏥 MedVision AI - Training & Fine-Tuning Pipeline")
    print("=" * 60)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[*] Compute Device: {device}")
    print(f"[*] Dataset Directory: {data_dir}")
    print(f"[*] Output Weights: {save_path}")

    # Load dataset
    full_dataset = MedicalDataset(
        root_dir=data_dir,
        transform=get_medical_transforms(is_train=True)
    )

    if len(full_dataset) == 0:
        print(f"[!] Error: No valid image files found in {data_dir}.")
        print("[!] Ensure class directories exist (e.g., Normal/, Pneumonia/, Cardiomegaly/, etc.)")
        return

    print(f"[*] Total Samples Loaded: {len(full_dataset)}")

    # Train / Val Split
    val_size = max(1, int(len(full_dataset) * eval_split))
    train_size = len(full_dataset) - val_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    print(f"[*] Train Size: {len(train_set)}, Validation Size: {len(val_set)}")

    # Initialize model
    model = MedVisionDetector(num_classes=len(MEDICAL_CONDITIONS))
    model.to(device)

    # Freeze earlier DenseNet blocks; fine-tune denseblock4 and custom_head
    for name, param in model.xrv_model.features.named_parameters():
        if "denseblock4" not in name and "norm5" not in name:
            param.requires_grad = False
    for param in model.xrv_model.classifier.parameters():
        param.requires_grad = False

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=1e-2
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        scheduler.step()
        train_loss = running_loss / max(1, total)
        train_acc = (correct / max(1, total)) * 100

        # Validation loop
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = (val_correct / max(1, val_total)) * 100
        val_loss = val_loss / max(1, val_total)

        print(f"Epoch [{epoch:02d}/{epochs:02d}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}%")

        if val_acc >= best_acc:
            best_acc = val_acc
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"  --> Saved new best checkpoint to {save_path}")

    elapsed = time.time() - start_time
    print("=" * 60)
    print(f"✅ Training completed in {elapsed:.1f}s. Best Val Accuracy: {best_acc:.1f}%")
    print(f"✅ Model weights saved to: {save_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MedVision Training Pipeline")
    parser.add_argument("--data_dir", type=str, default="data/train_dataset", help="Path to training dataset folder")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--save_path", type=str, default="vision/weights/medical_anomaly_model.pt", help="Path to save weights")
    args = parser.parse_args()

    train_model(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_path=args.save_path
    )
