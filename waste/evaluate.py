"""Compare baselines and trained networks, then write results/.

The final model and its confidence threshold are chosen on validation data.
The test set is only used to report the numbers.
"""
import json

import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from waste.data import CLASSES, ROOT, WasteDataset, eval_transform, make_splits
from waste.model import MODEL_DIR, get_device, load_checkpoint
from waste.train import predict

RESULTS = ROOT / "results"
TARGET_ACCURACY = 0.95


def scores(y, pred):
    return {"accuracy": round(float(accuracy_score(y, pred)), 4),
            "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4)}


def bootstrap_interval(y, pred, repeats=2000, seed=0):
    """95% interval for accuracy: how much it moves if the test photos are redrawn."""
    rng = np.random.default_rng(seed)
    right = np.asarray(y) == np.asarray(pred)
    means = right[rng.integers(0, len(right), (repeats, len(right)))].mean(axis=1)
    return [round(float(v), 4) for v in np.percentile(means, [2.5, 97.5])]


def pick_threshold(confidence, correct, target=TARGET_ACCURACY):
    """Lowest confidence at which the accepted predictions reach the target accuracy."""
    for percent in range(30, 100):
        accepted = confidence >= percent / 100
        if accepted.any() and correct[accepted].mean() >= target:
            return percent / 100
    return 0.99


def colour_histogram(image):
    a = np.asarray(image)
    return np.concatenate([np.histogram(a[..., c], 16, (0, 256), density=True)[0] for c in range(3)])


def main():
    RESULTS.mkdir(exist_ok=True)
    device = get_device()
    data = {name: WasteDataset(items, eval_transform()) for name, items in make_splits().items()}
    y = {name: np.array(ds.labels) for name, ds in data.items()}
    rows = {}

    hist = {name: np.stack([colour_histogram(im) for im in ds.images]) for name, ds in data.items()}
    for name, clf in {
        "majority class": DummyClassifier(),
        "colour histogram + logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    }.items():
        clf.fit(hist["train"], y["train"])
        rows[name] = {s: scores(y[s], clf.predict(hist[s])) for s in ("val", "test")}

    outputs = {}
    for path in sorted(MODEL_DIR.glob("*.pt")):
        model, ckpt = load_checkpoint(path)
        model.to(device)
        probs = {s: predict(model, DataLoader(data[s], 64), device)[0].numpy() for s in ("val", "test")}
        outputs[ckpt["arch"]] = probs
        rows[ckpt["arch"]] = {s: scores(y[s], probs[s].argmax(1)) for s in probs}

    chosen = max(outputs, key=lambda a: rows[a]["val"]["macro_f1"])
    val, test = outputs[chosen]["val"], outputs[chosen]["test"]
    threshold = pick_threshold(val.max(1), val.argmax(1) == y["val"])
    pred, accepted = test.argmax(1), test.max(1) >= threshold

    report = {
        "images": {s: len(ds) for s, ds in data.items()},
        "models": rows,
        "chosen_on_validation": chosen,
        "test_accuracy_95_interval": bootstrap_interval(y["test"], pred),
        "per_class": {c: {k: round(v, 3) for k, v in r.items()} for c, r in classification_report(
            y["test"], pred, target_names=CLASSES, output_dict=True, zero_division=0).items() if c in CLASSES},
        "confusion": confusion_matrix(y["test"], pred).tolist(),  # rows: true class
        "confidence_threshold": threshold,
        "test_share_answered": round(float(accepted.mean()), 4),
        "test_accuracy_when_answered": round(float((pred == y["test"])[accepted].mean()), 4),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
