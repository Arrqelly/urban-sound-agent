"""Обучение CNN на исходных группах UrbanSound8K."""

import argparse
import csv
import json
import os
from pathlib import Path


def split_recordings(rows, settings):
    test = [row for row in rows if int(row["fold"]) == settings["test_fold"]]
    test_sources = {row["fsID"] for row in test}
    validation = [
        row for row in rows
        if int(row["fold"]) == settings["val_fold"] and row["fsID"] not in test_sources
    ]
    held_out_sources = test_sources | {row["fsID"] for row in validation}
    train = [
        row for row in rows
        if int(row["fold"]) in settings["train_folds"] and row["fsID"] not in held_out_sources
    ]
    return train, validation, test


def load_features(dataset, rows, settings):
    import librosa
    import numpy as np

    from audio import make_spectrogram

    sample_rate = settings["sample_rate"]
    samples_per_clip = sample_rate * settings["duration"]
    frames = 1 + samples_per_clip // settings["hop_length"]
    features = np.empty((len(rows), settings["n_mels"], frames, 1), dtype=np.float32)
    labels = np.array([int(row["classID"]) for row in rows], dtype=np.int32)

    for index, row in enumerate(rows):
        path = dataset / "audio" / f"fold{row['fold']}" / row["slice_file_name"]
        samples, _ = librosa.load(path, sr=sample_rate, mono=True, duration=settings["duration"])
        if len(samples) == 0:
            raise ValueError(f"Пустой WAV: {path}")
        features[index, :, :, 0] = make_spectrogram(samples, settings)
    return features, labels


def create_model(input_shape, class_count):
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(16, 3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(32, 3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(class_count, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Путь к UrbanSound8K с папками audio и metadata")
    parser.add_argument("--output-dir", type=Path, default=Path("training"), help="Куда сохранить новые веса")
    parser.add_argument("--epochs", type=int, help="Максимальное число эпох")
    args = parser.parse_args()

    settings_path = Path(__file__).resolve().parent / "model" / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    epochs = settings["max_epochs"] if args.epochs is None else args.epochs
    if epochs <= 0:
        parser.error("--epochs должно быть больше нуля.")
    metadata = args.dataset / "metadata" / "UrbanSound8K.csv"
    if not metadata.is_file():
        parser.error(f"Файл разметки не найден: {metadata}")
    with metadata.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    train, validation, test = split_recordings(rows, settings)
    if not train or not validation or not test:
        parser.error("В разметке должны быть записи для обучения, валидации и теста.")

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
    import numpy as np
    import tensorflow as tf

    tf.keras.utils.set_random_seed(settings["seed"])
    print(f"Готовим спектрограммы. Обучение {len(train)}, валидация {len(validation)}, тест {len(test)}.", flush=True)
    X_train, y_train = load_features(args.dataset, train, settings)
    X_val, y_val = load_features(args.dataset, validation, settings)
    model = create_model(X_train.shape[1:], len(settings["class_names"]))
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=settings["batch_size"], verbose=2,
        callbacks=[
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=settings["lr_factor"],
                patience=settings["lr_patience"], min_lr=settings["min_lr"],
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=settings["early_stopping_patience"],
                restore_best_weights=True,
            ),
        ],
    )
    del X_train, X_val
    X_test, y_test = load_features(args.dataset, test, settings)
    metrics = model.evaluate(X_test, y_test, return_dict=True, verbose=0)
    print(f"Accuracy на fold{settings['test_fold']}: {metrics['accuracy']:.2%}")

    settings["max_epochs"] = epochs
    settings["baseline_accuracy"] = float(np.mean(y_test == np.bincount(y_train).argmax()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "urban_sound_model.keras"
    model.save(model_path)
    (args.output_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Веса сохранены в {model_path.resolve()}")


if __name__ == "__main__":
    main()
