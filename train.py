import argparse
import json
import random
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from sklearn.model_selection import train_test_split
from common import build_model, transform

def split_indices(targets, seed):
    indices = list(range(len(targets)))
    train, rest = train_test_split(indices, test_size=0.2, stratify=targets, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=[targets[i] for i in rest], random_state=seed)
    return train, val, test

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="models/efficientnet.pt")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--architecture", choices=["efficientnet", "baseline"], default="efficientnet")
    a = p.parse_args()
    if a.epochs < 1:
        p.error("epochs must be positive")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plain = ImageFolder(a.data, transform=transform())
    aug = ImageFolder(a.data, transform=transform(True))
    train, val, test = split_indices(plain.targets, a.seed)
    def loader(ds, ids, shuffle=False):
        return DataLoader(Subset(ds, ids), batch_size=a.batch, shuffle=shuffle, num_workers=a.workers)
    tr, va = loader(aug, train, True), loader(plain, val)
    model = build_model(len(plain.classes), pretrained=a.architecture == "efficientnet", architecture=a.architecture).to(device)
    if a.architecture == "efficientnet":
        for param in model.features.parameters():
            param.requires_grad = False
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=0.001)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    best = -1
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(a.epochs):
        if a.architecture == "efficientnet" and epoch == max(1, a.epochs // 2):
            for param in model.features.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
        model.train()
        if a.architecture == "efficientnet" and not any(p.requires_grad for p in model.features.parameters()):
            model.features.eval()
        total_loss = 0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in va:
                correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
        acc = correct / len(val)
        print(f"Epoch {epoch+1}: loss={total_loss/len(train):.4f} val_accuracy={acc:.4f}", flush=True)
        if acc > best:
            best = acc
            torch.save({"state": model.state_dict(), "classes": plain.classes, "architecture": a.architecture,
                        "seed": a.seed, "val_accuracy": acc}, out)
    out.with_suffix(".split.json").write_text(json.dumps({"train": train, "val": val, "test": test,
        "samples": [Path(f).relative_to(a.data).as_posix() for f, _ in plain.samples]}, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
