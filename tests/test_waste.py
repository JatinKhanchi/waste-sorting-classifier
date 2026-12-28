import numpy as np
import torch
from PIL import Image

from waste.data import BLOCK_SIZE, CLASSES, assign_blocks, eval_transform, file_number, make_splits
from waste.evaluate import bootstrap_interval, pick_threshold
from waste.model import build_model
from waste.predict import explain, paint_heat, predict_image


def fake_dataset(root, per_class=100):
    for cls in CLASSES:
        (root / cls).mkdir()
        for i in range(1, per_class + 1):
            Image.new("RGB", (8, 8)).save(root / cls / f"{cls}{i}.jpg")
    return root


def test_splits_cover_everything_once_and_keep_blocks_together(tmp_path):
    splits = make_splits(fake_dataset(tmp_path))
    paths = [p for items in splits.values() for p, _ in items]
    assert len(paths) == len(set(paths)) == 100 * len(CLASSES)
    owner = {}
    for name, items in splits.items():
        assert {label for _, label in items} == set(range(len(CLASSES)))
        for path, label in items:
            block = (label, file_number(path) // BLOCK_SIZE)
            assert owner.setdefault(block, name) == name


def test_split_depends_only_on_seed():
    assert assign_blocks(range(200), 1) == assign_blocks(range(200), 1)
    assert assign_blocks(range(200), 1) != assign_blocks(range(200), 2)


def test_threshold_reaches_target_accuracy():
    confidence = np.array([0.4, 0.5, 0.8, 0.9])
    correct = np.array([False, False, True, True])
    t = pick_threshold(confidence, correct, target=1.0)
    assert 0.5 < t <= 0.8


def test_bootstrap_interval_contains_the_accuracy():
    y = np.zeros(200, int)
    pred = np.r_[np.zeros(160, int), np.ones(40, int)]
    low, high = bootstrap_interval(y, pred)
    assert low < 0.8 < high


def test_eval_transform_accepts_any_image_size():
    assert eval_transform()(Image.new("RGB", (640, 333))).shape == (3, 224, 224)


def test_prediction_and_heatmap_shapes():
    torch.manual_seed(0)
    model = build_model("mobilenet_v3_large", pretrained=False).eval()
    image = Image.new("RGBA", (300, 200), "red")  # PNG uploads may have transparency
    result = predict_image(model, image, threshold=1.01)
    assert abs(sum(result["probabilities"].values()) - 1) < 1e-4
    assert result["sure"] is False
    assert explain(model, "mobilenet_v3_large", image).size == (300, 200)


def test_heat_colours_run_from_blue_to_red():
    painted = np.asarray(paint_heat(Image.new("RGB", (2, 1), "grey"), np.array([[0.0, 1.0]]))).astype(int)
    cold, hot = painted[0]
    assert cold[2] > cold[0] and hot[0] > hot[2]
