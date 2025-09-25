import argparse
import json
import os
from pathlib import Path
from typing import Tuple

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset
import yaml


class FolderDataset(Dataset):
    def __init__(self, root: str, split: str, img_size: int, augment: bool = False) -> None:
        self.samples = []
        # Accept common directory name variants
        class_aliases = {
            0: ["negative", "non-varicose", "non_varicose", "normal", "healthy"],
            1: ["positive", "varicose", "varicose-vein", "varicose_vein"],
        }

        split_dir = Path(root) / split
        # Gather images from any alias directories present
        for label, aliases in class_aliases.items():
            for alias in aliases:
                cls_dir = split_dir / alias
                if not cls_dir.exists():
                    continue
                for p in cls_dir.rglob("*.jpg"):
                    self.samples.append((str(p), label))
                for p in cls_dir.rglob("*.jpeg"):
                    self.samples.append((str(p), label))
                for p in cls_dir.rglob("*.png"):
                    self.samples.append((str(p), label))

        self.transform = self._build_transform(img_size, augment)

    @staticmethod
    def _build_transform(img_size: int, augment: bool) -> A.Compose:
        transforms = [A.LongestMaxSize(img_size), A.PadIfNeeded(img_size, img_size, border_mode=cv2.BORDER_CONSTANT)]
        if augment:
            transforms += [
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.5),
                A.ColorJitter(p=0.3),
            ]
        transforms += [A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()]
        return A.Compose(transforms)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self.transform(image=img)["image"]
        return img, torch.tensor(label, dtype=torch.long)


def build_model(arch: str, pretrained: bool) -> nn.Module:
    model = getattr(torchvision.models, arch)(weights=torchvision.models.ResNet18_Weights.DEFAULT if pretrained and arch == "resnet18" else None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)
    return model


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    probs = []
    targets = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images).squeeze(1)
            prob = torch.sigmoid(logits)
            preds = (prob >= 0.5).long()
            correct += (preds == labels).sum().item()
            total += labels.numel()
            probs.append(prob.cpu())
            targets.append(labels.cpu())
    acc = correct / max(total, 1)
    return acc, 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/veins.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = cfg["data"]["root"]
    img_size = int(cfg["data"].get("img_size", 224))
    batch_size = int(cfg["data"].get("batch_size", 16))
    num_workers = int(cfg["data"].get("num_workers", 2))

    epochs = int(cfg["train"].get("epochs", 10))
    lr = float(cfg["train"].get("lr", 1e-3))
    weight_decay = float(cfg["train"].get("weight_decay", 1e-4))
    freeze_backbone_epochs = int(cfg["train"].get("freeze_backbone_epochs", 2))
    seed = int(cfg["train"].get("seed", 42))

    arch = cfg["model"].get("arch", "resnet18")
    pretrained = bool(cfg["model"].get("pretrained", True))
    out_dir = Path(cfg.get("output_dir", "models/veins"))
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Resolve validation split name (support both 'val' and 'valid')
    val_split = "val"
    if not (Path(root) / val_split).exists() and (Path(root) / "valid").exists():
        val_split = "valid"

    train_ds = FolderDataset(root, "train", img_size, augment=True)
    val_ds = FolderDataset(root, val_split, img_size, augment=False)
    test_ds = FolderDataset(root, "test", img_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_model(arch, pretrained).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    # Optionally freeze backbone first
    if freeze_backbone_epochs > 0:
        for name, param in model.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False

    best_val_acc = -1.0
    for epoch in range(epochs):
        model.train()
        if epoch == freeze_backbone_epochs:
            for param in model.parameters():
                param.requires_grad = True
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.float().to(device)
            optimizer.zero_grad()
            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)

        val_acc, _ = evaluate(model, val_loader, device)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), out_dir / "best.pt")
        print(f"Epoch {epoch+1}/{epochs} - train_loss: {running_loss/max(len(train_ds),1):.4f} val_acc: {val_acc:.4f}")

    # Test
    if (out_dir / "best.pt").exists():
        model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    test_acc, _ = evaluate(model, test_loader, device)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"val_acc": best_val_acc, "test_acc": test_acc}, f, indent=2)
    print("Saved best model and metrics to", out_dir)


if __name__ == "__main__":
    main()


