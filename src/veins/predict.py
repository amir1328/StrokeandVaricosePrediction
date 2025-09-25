import argparse
import json
from pathlib import Path

import cv2
import torch
import torchvision
import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_transform(img_size: int) -> A.Compose:
    return A.Compose([
        A.LongestMaxSize(img_size),
        A.PadIfNeeded(img_size, img_size, border_mode=cv2.BORDER_CONSTANT),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def build_model(arch: str) -> torch.nn.Module:
    model = getattr(torchvision.models, arch)(weights=None)
    in_features = model.fc.in_features
    model.fc = torch.nn.Linear(in_features, 1)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict varicose vein presence on an image")
    parser.add_argument("--model_dir", type=str, default="models/veins")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--arch", type=str, default="resnet18")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.arch)
    state_path = Path(args.model_dir) / "best.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"Weights not found at {state_path}. Train first.")
    model.load_state_dict(torch.load(state_path, map_location=device))
    model.to(device).eval()

    transform = build_transform(args.img_size)
    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(args.image)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = transform(image=img)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        prob = torch.sigmoid(model(tensor).squeeze(1)).item()
    pred = int(prob >= 0.5)
    out = {"probability_positive": prob, "prediction": pred, "label_map": {"0": "negative", "1": "positive"}}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()


