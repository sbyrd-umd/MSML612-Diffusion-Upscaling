"""Fine-tune a land-use classifier on original training images."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from landuse_classifier import LandUseDataset, create_model, load_classification_split, normalize, split_hash
from srcnn import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "split.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "landuse_classifier.pt")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "classifier")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=612)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("--epochs, --batch-size, and --learning-rate must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    split, images_dir, classes = load_classification_split(args.split)
    train_data = LandUseDataset(split, images_dir, classes, "train")
    val_data = LandUseDataset(split, images_dir, classes, "val")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)
    model = create_model(len(classes), pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = torch.nn.CrossEntropyLoss()
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.results_dir / "classifier_training_history.json"
    history = []
    best_accuracy = -1.0
    print(f"Device: {device}; train: {len(train_data)}; validation: {len(val_data)}; classes: {len(classes)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(normalize(images)), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(images)

        model.eval()
        correct = 0
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(normalize(images))
                val_loss += criterion(logits, labels).item() * len(images)
                correct += (logits.argmax(dim=1) == labels).sum().item()
        accuracy = correct / len(val_data)
        history.append({
            "epoch": epoch, "train_loss": train_loss / len(train_data),
            "validation_loss": val_loss / len(val_data), "validation_accuracy": accuracy,
        })
        print(f"Epoch {epoch:03d}/{args.epochs}: train loss={history[-1]['train_loss']:.4f}, "
              f"validation accuracy={accuracy:.2%}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save({
                "model_state_dict": model.state_dict(), "architecture": "resnet18",
                "pretrained_weights": "IMAGENET1K_V1", "classes": classes,
                "split_sha256": split_hash(args.split), "epoch": epoch,
                "validation_accuracy": accuracy, "seed": args.seed,
            }, args.checkpoint)
            print(f"Saved best checkpoint: {args.checkpoint}")
        history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()
