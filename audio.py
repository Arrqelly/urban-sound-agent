"""Локальная обработка WAV и запуск компактной CNN."""

import json
import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import tensorflow as tf


MODEL_DIR = Path(__file__).resolve().parent / "model"
MAX_RECORDING_SECONDS = 120
LOW_SCORE = 0.60
SMALL_GAP = 0.15


def make_spectrogram(samples, settings):
    samples = librosa.util.fix_length(samples, size=settings["sample_rate"] * settings["duration"])
    mel = librosa.feature.melspectrogram(
        y=samples, sr=settings["sample_rate"], n_mels=settings["n_mels"],
        n_fft=settings["n_fft"], hop_length=settings["hop_length"],
    )
    if mel.max() == 0:
        return np.zeros_like(mel, dtype=np.float32)
    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80)
    return np.clip((mel_db + 80) / 80, 0, 1).astype(np.float32)


class AudioAnalyzer:
    def __init__(self, path, model_dir=MODEL_DIR):
        path = Path(path)
        model_dir = Path(model_dir)
        if path.suffix.lower() != ".wav" or not path.is_file():
            raise ValueError("Укажите существующий WAV-файл.")
        try:
            info = sf.info(path)
        except sf.LibsndfileError as error:
            raise ValueError("Не удалось прочитать WAV-файл.") from error
        if info.format not in {"WAV", "WAVEX", "RF64"} or info.frames == 0:
            raise ValueError("Файл должен содержать звук в формате WAV.")
        if info.duration > MAX_RECORDING_SECONDS:
            raise ValueError(f"Для этой версии нужен WAV не длиннее {MAX_RECORDING_SECONDS} секунд.")

        settings_path = model_dir / "settings.json"
        model_path = model_dir / "urban_sound_model.keras"
        if not settings_path.is_file() or not model_path.is_file():
            raise ValueError(f"В папке {model_dir} нужны settings.json и urban_sound_model.keras.")
        self.settings = json.loads(settings_path.read_text(encoding="utf-8"))
        self.sample_rate = self.settings["sample_rate"]
        self.clip_size = self.sample_rate * self.settings["duration"]
        self.samples, _ = librosa.load(path, sr=self.sample_rate, mono=True)
        self.duration = len(self.samples) / self.sample_rate
        self.model = tf.keras.models.load_model(model_path, compile=False)

    def classify_clip(self, start_seconds=0.0, duration_seconds=4.0):
        if not math.isfinite(start_seconds) or not 0 <= start_seconds < self.duration:
            raise ValueError("Начало фрагмента должно находиться внутри записи.")
        if not math.isfinite(duration_seconds) or not 0 < duration_seconds <= self.settings["duration"]:
            raise ValueError("Длительность фрагмента должна быть больше 0 и не больше 4 секунд.")
        start = int(start_seconds * self.sample_rate)
        end = min(start + max(1, round(duration_seconds * self.sample_rate)), len(self.samples))
        return self._classify_windows([(start, end)])[0]

    def scan_recording(self):
        windows = [
            (start, min(start + self.clip_size, len(self.samples)))
            for start in range(0, len(self.samples), self.clip_size)
        ]
        return self._classify_windows(windows)

    def _classify_windows(self, windows):
        results, features, positions = [], [], []
        for start, end in windows:
            result = {
                "start": round(start / self.sample_rate, 4),
                "end": round(end / self.sample_rate, 4),
                "label": None,
                "score": None,
                "alternative": None,
                "alternative_score": None,
                "needs_review": True,
            }
            samples = self.samples[start:end]
            if np.any(samples):
                features.append(make_spectrogram(samples, self.settings))
                positions.append(len(results))
            results.append(result)

        if features:
            inputs = np.stack(features)[..., np.newaxis]
            predictions = self.model.predict(inputs, verbose=0)
            classes = self.settings["class_names"]
            for index, scores in zip(positions, predictions):
                first, second = np.argsort(scores)[-2:][::-1]
                score, alternative = float(scores[first]), float(scores[second])
                results[index].update(
                    label=classes[first], score=round(score, 4),
                    alternative=classes[second], alternative_score=round(alternative, 4),
                    needs_review=score < LOW_SCORE or score - alternative < SMALL_GAP,
                )
        return results
