# Bharat Pashudhan App — Breed Identification Prototype

This prototype delivers an **offline-first breed recognizer** for **cattle & buffalo** using a **TensorFlow Lite** model on Android, with an optional **Flask API** for cloud fallback and a simple **integration contract** for BPA.

## What’s inside

```
bpa-breed-prototype/
├── README.md
├── data/
│   └── breed_master.csv
├── ml/
│   ├── requirements.txt
│   ├── train.py
│   └── labels.txt                 # to be generated after training (sample included in assets for Android)
├── android/
│   └── BreedSDK/
│       └── src/main/
│           ├── AndroidManifest.xml
│           ├── assets/
│           │   ├── model.tflite   # placeholder; replace with your trained model
│           │   └── labels.txt     # placeholder label map
│           └── java/com/bpa/breedsdk/
│               ├── BreedSdk.kt
│               └── ImageUtils.kt
├── server/
│   └── api/
│       └── app.py                 # optional cloud fallback
├── integration/
│   └── bpa_intent_contract.md
└── documents/
    └── privacy_model_card.md
```

## Quick start

### 1) Train a small model & export to TFLite
```bash
cd ml
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Put your training images under ../data/images/<CLASS_NAME>/*.jpg
# e.g. ../data/images/Sahiwal/..., ../data/images/Gir/...

python train.py \
  --data_dir ../data/images \
  --output_dir ./artifacts \
  --img_size 224 \
  --batch_size 32 \
  --epochs 10 \
  --quantize int8
```

This produces:
- `artifacts/model_fp32.tflite`
- `artifacts/model_int8.tflite` (if quantize=int8)
- `artifacts/labels.txt`

Copy your chosen `.tflite` and `labels.txt` into the Android assets folder:
```
cp artifacts/model_int8.tflite ../android/BreedSDK/src/main/assets/model.tflite
cp artifacts/labels.txt ../android/BreedSDK/src/main/assets/labels.txt
```

### 2) Build the Android SDK
Open `android/BreedSDK` in Android Studio and build. You can publish as an AAR or include as a module.

**Usage from BPA (Kotlin):**
```kotlin
val predictor = BreedSdk(context)
val (top3, flags) = predictor.predict(bitmap)
// top3: List<Pair<String, Float>>
// flags: mapOf("isLowConfidence" to Boolean)
```

### 3) Optional cloud fallback
```bash
cd server/api
python3 -m venv .venv && source .venv/bin/activate
pip install flask tensorflow pillow numpy
export BPA_MODEL_PATH="../../android/BreedSDK/src/main/assets/model.tflite"
python app.py
```

### Dataset format
Place images by class directory under `data/images/<CLASS>/*.jpg`. Update/extend `data/breed_master.csv` for metadata and aliases.

---

## Notes
- This is an MVP: accuracy depends on data quality/coverage.
- Use the **“Other / Crossbred”** class for uncertain/cross animals.
- Calibrate threshold `LOW_CONF_THRESHOLD` in `BreedSdk.kt` per real-world validation.
- See `documents/privacy_model_card.md` for data governance and limitations.
