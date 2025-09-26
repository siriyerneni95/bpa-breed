import os
from flask import Flask, request, jsonify
import numpy as np
from PIL import Image
import io
import tensorflow as tf

MODEL_PATH = os.environ.get("BPA_MODEL_PATH", "./model.tflite")
LABELS_PATH = os.environ.get("BPA_LABELS_PATH", "../../android/BreedSDK/src/main/assets/labels.txt")
IMG_SIZE = int(os.environ.get("BPA_IMG_SIZE", "224"))
LOW_CONF_THRESHOLD = float(os.environ.get("BPA_LOW_CONF", "0.45"))

app = Flask(__name__)

# Load labels
with open(LABELS_PATH, "r") as f:
    LABELS = [line.strip() for line in f.readlines()]

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def preprocess(img: Image.Image):
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.array(img).astype("float32") / 255.0
    x = np.expand_dims(x, axis=0)
    if input_details[0]["dtype"] == np.uint8:
        # simple uint8 scaling; real int8 calibration may differ
        x = (x * 255).astype("uint8")
    return x

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error":"no image"}), 400
    img = Image.open(request.files["image"].stream)
    x = preprocess(img)
    interpreter.set_tensor(input_details[0]["index"], x)
    interpreter.invoke()
    y = interpreter.get_tensor(output_details[0]["index"])[0]
    # normalize to float confidences if needed
    y = y.astype("float32")
    # softmax if not already
    if np.max(y) > 1.2 or np.min(y) < 0.0:
        exp = np.exp(y - np.max(y))
        y = exp / np.sum(exp)
    pairs = list(zip(LABELS, y.tolist()))
    pairs.sort(key=lambda z: z[1], reverse=True)
    top3 = [{"label": lbl, "confidence": float(conf)} for lbl, conf in pairs[:3]]
    is_low = (top3[0]["confidence"] if top3 else 0.0) < LOW_CONF_THRESHOLD
    return jsonify({"top3": top3, "flags": {"isLowConfidence": is_low}})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
