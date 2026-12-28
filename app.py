"""WasteWise: photograph an item and find out which bin it goes in."""
import base64
import io
import json
from pathlib import Path
from threading import Lock

from flask import Flask, abort, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError

from materials import MATERIALS, STREAMS
from waste.data import CLASSES, ROOT
from waste.predict import explain, load_final_model, predict_image

MAX_UPLOAD_MB = 15
SAMPLES = Path(__file__).parent / "static" / "samples"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
model, arch, threshold = load_final_model()
metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
one_at_a_time = Lock()


def open_photo(file):
    """Open an upload, turn it the right way up and shrink it."""
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    image.thumbnail((900, 900))
    return image


def data_uri(image):
    """Put the photo inside the page itself, so nothing is saved on the server."""
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def scan(image):
    with one_at_a_time:
        result = predict_image(model, image, threshold)
        heatmap = explain(model, arch, image)
    return dict(result, photo=data_uri(image), heatmap=data_uri(heatmap),
                guesses=list(result["probabilities"].items()))


def page(result=None, error=None, status=200):
    return render_template("scan.html", result=result, error=error, materials=MATERIALS,
                           classes=CLASSES, threshold=threshold, streams=STREAMS, m=metrics), status


@app.get("/")
def home():
    return page()


@app.post("/")
def upload():
    file = request.files.get("photo")
    if not file or not file.filename:
        return page(error="Choose a photo first.", status=400)
    try:
        image = open_photo(file.stream)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return page(error="That file couldn't be opened as a photo. Try a JPG, PNG or WebP.", status=400)
    return page(scan(image))


@app.get("/sample/<name>")
def sample(name):
    if name not in CLASSES:
        abort(404)
    return page(scan(open_photo(SAMPLES / f"{name}.jpg")))


@app.get("/results")
def results():
    return render_template("results.html", m=metrics, classes=CLASSES)


@app.errorhandler(413)
def too_big(_):
    return page(error=f"That photo is over {MAX_UPLOAD_MB} MB. Try a smaller one.", status=413)


if __name__ == "__main__":
    app.run()
