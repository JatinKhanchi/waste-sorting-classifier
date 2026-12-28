"""Pretrained networks with a new final layer for the six waste classes."""
import torch
from torch import nn
from torchvision import models

from waste.data import CLASSES, ROOT

MODEL_DIR = ROOT / "models"
BUILDERS = {
    "mobilenet_v3_large": (models.mobilenet_v3_large, "IMAGENET1K_V2"),
    "efficientnet_b0": (models.efficientnet_b0, "IMAGENET1K_V1"),
    "resnet50": (models.resnet50, "IMAGENET1K_V2"),
}


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def build_model(arch, pretrained=True):
    builder, weights = BUILDERS[arch]
    model = builder(weights=weights if pretrained else None)
    if arch == "resnet50":
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    return model


def last_conv_block(model, arch):
    """The layer Grad-CAM reads from."""
    return model.layer4 if arch == "resnet50" else model.features[-1]


def save_checkpoint(model, arch, **info):
    MODEL_DIR.mkdir(exist_ok=True)
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save({"arch": arch, "classes": CLASSES, "state": state, **info}, MODEL_DIR / f"{arch}.pt")


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state"])
    return model.eval(), ckpt
