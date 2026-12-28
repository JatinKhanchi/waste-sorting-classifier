"""Classify one photo and show which part of it the network used."""
import argparse
import json

import numpy as np
import torch
from PIL import Image

from waste.data import CLASSES, ROOT, eval_transform
from waste.model import MODEL_DIR, last_conv_block, load_checkpoint


def load_final_model():
    """Return the model chosen in results/metrics.json, its name and its threshold."""
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    arch = metrics["chosen_on_validation"]
    model, _ = load_checkpoint(MODEL_DIR / f"{arch}.pt")
    model.requires_grad_(False)  # only the heatmap needs gradients, and not for the weights
    return model, arch, metrics["confidence_threshold"]


@torch.no_grad()
def predict_image(model, image, threshold):
    probs = model(eval_transform()(image.convert("RGB"))[None]).softmax(1)[0].tolist()
    ranked = sorted(zip(CLASSES, probs), key=lambda p: -p[1])
    return {"label": ranked[0][0], "confidence": ranked[0][1],
            "sure": ranked[0][1] >= threshold, "probabilities": dict(ranked)}


def explain(model, arch, image):
    """Grad-CAM: weight the last feature maps by how much they raise the top score."""
    image = image.convert("RGB")
    saved = {}

    def keep(_module, _inputs, output):
        output.retain_grad()
        saved["maps"] = output

    hook = last_conv_block(model, arch).register_forward_hook(keep)
    try:
        with torch.enable_grad():
            model(eval_transform()(image)[None].requires_grad_()).max().backward()
    finally:
        hook.remove()
    maps, grads = saved["maps"], saved["maps"].grad
    cam = (maps * grads.mean((2, 3), keepdim=True)).sum(1)[0].clamp(min=0).detach().numpy()
    cam = Image.fromarray(np.uint8(255 * cam / (cam.max() + 1e-8))).resize(image.size, Image.BICUBIC)
    return paint_heat(image, np.asarray(cam) / 255)


def paint_heat(image, strength):
    """Tint a photo from dark blue (ignored) through yellow to red (mattered most)."""
    colour = np.stack([np.interp(strength, [0, 0.5, 1], stops) for stops in
                       ([15, 255, 255], [30, 200, 50], [80, 0, 20])], axis=-1)
    alpha = (0.55 - 0.1 * strength)[..., None]
    return Image.fromarray(np.uint8((1 - alpha) * np.asarray(image) + alpha * colour))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify one photo")
    parser.add_argument("image")
    net, _, limit = load_final_model()
    print(json.dumps(predict_image(net, Image.open(parser.parse_args().image), limit), indent=2))
