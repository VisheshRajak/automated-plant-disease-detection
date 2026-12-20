import argparse
import json
from pathlib import Path
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset
from common import load_model, transform

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="models/efficientnet.pt")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(a.model, device)
    ds = ImageFolder(a.data, transform=transform())
    split = json.loads(Path(a.model).with_suffix(".split.json").read_text(encoding="utf-8"))
    if classes != ds.classes or split["samples"] != [Path(f).relative_to(a.data).as_posix() for f, _ in ds.samples]:
        raise ValueError("Dataset differs from training dataset")
    truth, pred = [], []
    with torch.no_grad():
        for x, y in DataLoader(Subset(ds, split["test"]), batch_size=32):
            truth.extend(y.tolist())
            pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = classification_report(truth, pred, labels=list(range(len(classes))), target_names=classes, zero_division=0, output_dict=True)
    report["test_accuracy"] = accuracy_score(truth, pred)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(18, 16))
    ConfusionMatrixDisplay.from_predictions(truth, pred, labels=list(range(len(classes))), display_labels=classes,
        xticks_rotation=90, colorbar=False, ax=ax, cmap="Blues")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"Test accuracy: {report['test_accuracy']:.4f}")

if __name__ == "__main__":
    main()
