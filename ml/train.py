import os, argparse, pathlib, numpy as np, pandas as pd, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils.class_weight import compute_class_weight

def build_ds(data_dir, img_size, batch_size, val_split=0.15, seed=1337):
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='categorical',
        validation_split=val_split,
        subset='training',
        seed=seed,
        image_size=(img_size, img_size),
        batch_size=batch_size,
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='categorical',
        validation_split=val_split,
        subset='validation',
        seed=seed,
        image_size=(img_size, img_size),
        batch_size=batch_size,
    )
    class_names = train_ds.class_names
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.shuffle(1024).prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    return train_ds, val_ds, class_names

def augment_layer(img_size):
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
        layers.RandomBrightness(0.1),
    ])

def build_model(num_classes, img_size):
    inputs = layers.Input(shape=(img_size, img_size, 3))
    x = layers.Rescaling(1./255)(inputs)
    x = augment_layer(img_size)(x)
    base = tf.keras.applications.EfficientNetB0(include_top=False, input_tensor=x, pooling="avg", weights=None)
    x = layers.Dropout(0.25)(base.output)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model

def export_labels(class_names, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "labels.txt"), "w") as f:
        for name in class_names:
            f.write(name + "\n")

def export_tflite(model, out_dir, quantize=None, representative_ds=None):
    os.makedirs(out_dir, exist_ok=True)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()
        open(os.path.join(out_dir, "model_fp16.tflite"), "wb").write(tflite_model)
    elif quantize == "int8":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        if representative_ds is not None:
            def rep_data_gen():
                for batch, _ in representative_ds.take(100):
                    yield [tf.cast(batch, tf.float32)]
            converter.representative_dataset = rep_data_gen
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.uint8
        tflite_model = converter.convert()
        open(os.path.join(out_dir, "model_int8.tflite"), "wb").write(tflite_model)
    else:
        tflite_model = converter.convert()
        open(os.path.join(out_dir, "model_fp32.tflite"), "wb").write(tflite_model)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--output_dir", default="./artifacts")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--quantize", choices=[None, "float16", "int8"], default="int8")
    args = ap.parse_args()

    train_ds, val_ds, class_names = build_ds(args.data_dir, args.img_size, args.batch_size)
    model = build_model(len(class_names), args.img_size)
    callbacks = [
        keras.callbacks.ModelCheckpoint(os.path.join(args.output_dir, "best.keras"),
                                        monitor="val_accuracy", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    export_labels(class_names, args.output_dir)
    # Export TFLite (with quantization)
    export_tflite(model, args.output_dir, quantize=args.quantize, representative_ds=train_ds)
