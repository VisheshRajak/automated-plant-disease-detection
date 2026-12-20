from pathlib import Path
import torch
from torch import nn
from torchvision import models, transforms

SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

def transform(training=False):
    ops = [transforms.Resize((SIZE, SIZE))]
    if training:
        ops += [transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(20),
                transforms.RandomResizedCrop(SIZE, scale=(0.8, 1.0)),
                transforms.ColorJitter(brightness=0.15)]
    return transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

class BaselineCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.layers(x)

def build_model(n_classes, pretrained=False, architecture="efficientnet"):
    if architecture == "baseline":
        return BaselineCNN(n_classes)
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    return model

def load_model(path, device):
    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    model = build_model(len(checkpoint["classes"]), architecture=checkpoint.get("architecture", "efficientnet"))
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval(), checkpoint["classes"]

def predict(model, image, device, cam=False):
    x = transform()(image.convert("RGB")).unsqueeze(0).to(device)
    if not cam:
        with torch.no_grad():
            return model(x).softmax(1)[0].cpu(), None
    features = []
    def capture(module, inputs, output):
        output.retain_grad()
        features.append(output)
    target = model.features[-1] if hasattr(model, "features") else model.layers[6]
    handle = target.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            x.requires_grad_(True)
            logits = model(x)
            index = logits.argmax(1).item()
            model.zero_grad(set_to_none=True)
            logits[0, index].backward()
            f = features[0]
            weights = f.grad.mean(dim=(2, 3), keepdim=True)
            heat = (weights * f).sum(1, keepdim=True).relu()
            heat = torch.nn.functional.interpolate(heat, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
            heat = heat / heat.max().clamp_min(1e-8)
            return logits.detach().softmax(1)[0].cpu(), heat.detach().cpu().numpy()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
