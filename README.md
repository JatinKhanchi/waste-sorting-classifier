# WasteWise

A Python web app that looks at a photo of a waste item, says which bin it goes in
and shows how to prepare it. It uses a neural network fine-tuned on 2,527 photos.

![WasteWise recognising a plastic bottle, with a heatmap over the photo](docs/screenshot.jpg)

## Features

- Drop in a photo and get the material: cardboard, glass, metal, paper, plastic or non-recyclable
- Heatmap of the areas that affected the answer most
- Says "Not sure" instead of guessing when confidence is low
- Three disposal tips for each material, and a guide to India's four household waste streams
- A results page with the real test score and the mistakes
- Uploaded photos are not saved

## Results

Measured on 370 photos that were not used for training or for choosing the model:

| Model | Test accuracy |
|---|---|
| Always guess the most common class | 24.3% |
| Colours only (logistic regression) | 58.1% |
| **MobileNetV3, used in the app** | **93.2%** |
| EfficientNet-B0 | 93.8% |

- MobileNetV3 was chosen because it did better on the separate validation photos
  (92.6% against 90.5%). Picking the winner on the test photos would be unfair.
- 95% interval for the accuracy: 90.5% to 95.7%.
- The app answers when it is at least 71% confident. That covered 96.2% of the
  test photos, and 95.5% of those answers were right.
- TrashNet photos were taken in sequence, so neighbours look alike. Each run of ten
  file numbers stays in one split, which stops near-copies leaking into the test set.

## Limits

- It only knows six materials. For anything else, such as food, batteries or a
  landscape, it often gives a confident wrong answer.
- It learned from single items on plain backgrounds. Cluttered photos will do worse.
- Non-recyclable waste is its weakest class: 13 of 19 test photos were right.
- The tips are general advice for India's wet, dry, sanitary and special care
  waste streams. Local rules can differ.

## Run it

Needs Python 3.12 or newer. The trained model is included.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>. On a Mac, if port 5000 is taken by AirPlay, use
`flask run --port 5050` and open that port instead.

## How it works

| File | Job |
|---|---|
| `app.py` | Flask pages and photo upload |
| `materials.py` | Bin, examples and tips for each material, and the four waste streams |
| `waste/data.py` | Loads the photos and splits them |
| `waste/model.py` | Pretrained networks with a new last layer |
| `waste/train.py` | Fine-tunes one network |
| `waste/evaluate.py` | Compares the models and writes `results/metrics.json` |
| `waste/predict.py` | Classifies one photo and makes the heatmap |
| `static/upload.js` | Drag and drop, and the falling photo |

**Training.** The network starts with ImageNet weights, and all layers are then
trained for 12 epochs. Rare classes count for more in the loss, because there are
137 photos of trash and 594 of paper.

**Heatmap.** Grad-CAM: the last feature maps are weighted by how much each one
raises the winning score, added up, and laid over the photo.

## Train it yourself

Download `dataset-resized.zip` from the [TrashNet repository](https://github.com/garythung/trashnet/tree/master/data)
and put its six folders in `data/trashnet/`. Then:

```bash
pip install -r requirements-dev.txt
python -m waste.train --arch mobilenet_v3_large
python -m waste.train --arch efficientnet_b0
python -m waste.evaluate
```

Each model took under 8 minutes on an Apple M3.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Data

Trained on the public [TrashNet](https://github.com/garythung/trashnet) photo dataset (MIT licence).
The six sample photos in `static/samples` come from its test split here.

## Licence

MIT
