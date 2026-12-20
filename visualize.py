import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import torch
from common import load_model, predict

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/efficientnet.pt")
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="results/gradcam.png")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_model(a.model, device)
    image = Image.open(a.image).convert("RGB")
    scores, heat = predict(model, image, device, cam=True)
    index = int(scores.argmax())
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(image)
    axes[0].set_title("Input")
    axes[1].imshow(image.resize((224, 224)))
    axes[1].imshow(heat, cmap="jet", alpha=0.4, vmin=0, vmax=1)
    axes[1].set_title(f"{classes[index]} ({float(scores[index]):.1%})", fontsize=9)
    for ax in axes:
        ax.axis("off")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    main()
