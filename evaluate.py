"""Собирает два демо-WAV и проверяет сценарии агента."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter


PROJECT = Path(__file__).resolve().parent
CLIP_SECONDS = 4
REPEATS = 3


def prepare_recording(dataset, output, clips, sample_rate, fold):
    import librosa
    import numpy as np
    import soundfile as sf

    clip_size = CLIP_SECONDS * sample_rate
    parts = []
    for filename, _ in clips:
        if filename is None:
            parts.append(np.zeros(clip_size, dtype=np.float32))
            continue
        path = dataset / "audio" / f"fold{fold}" / filename
        if not path.is_file():
            raise ValueError(f"Файл UrbanSound8K не найден: {path}")
        samples, _ = librosa.load(path, sr=sample_rate, mono=True, duration=CLIP_SECONDS)
        parts.append(librosa.util.fix_length(samples, size=clip_size))
    sf.write(output, np.concatenate(parts), sample_rate, subtype="FLOAT")


def expected_windows(clips, interval):
    if interval is not None:
        start, end = interval
        return [(start, end, clips[start // CLIP_SECONDS][1])]
    return [
        (index * CLIP_SECONDS, (index + 1) * CLIP_SECONDS, label)
        for index, (_, label) in enumerate(clips)
    ]


def evidence_matches(windows, expected):
    observed = {(row["start"], row["end"], row["label"]) for row in windows}
    return all(tuple(window) in observed for window in expected)


def timed(operation):
    start = perf_counter()
    result = operation()
    return result, (perf_counter() - start) * 1000


def compare_windows(analyzer, start, end):
    def one_clip():
        return [analyzer.classify_clip(start, end - start)]

    clip_times, scan_times = [], []
    for repeat in range(REPEATS):
        if repeat % 2:
            scan, scan_ms = timed(analyzer.scan_recording)
            clip, clip_ms = timed(one_clip)
        else:
            clip, clip_ms = timed(one_clip)
            scan, scan_ms = timed(analyzer.scan_recording)
        clip_times.append(clip_ms)
        scan_times.append(scan_ms)
    return clip, {
        "clip_windows": len(clip),
        "scan_windows": len(scan),
        "clip_cnn_windows": sum(window["label"] is not None for window in clip),
        "scan_cnn_windows": sum(window["label"] is not None for window in scan),
        "clip_ms": round(median(clip_times), 2),
        "scan_ms": round(median(scan_times), 2),
    }


def evaluate_local(case, analyzer, expected):
    interval = case.get("interval")
    if interval is None:
        windows = analyzer.scan_recording()
        return {"evidence_matches": evidence_matches(windows, expected), "windows": windows}
    windows, comparison = compare_windows(analyzer, *interval)
    return {
        "evidence_matches": evidence_matches(windows, expected),
        "windows": windows,
        "comparison": comparison,
    }


def evaluate_live(case, model, analyzer, expected):
    from agent import analyze_request

    try:
        (answer, steps, windows), elapsed = timed(
            lambda: analyze_request(model, analyzer, case["question"])
        )
    except RuntimeError as error:
        return {"error": str(error), "first_tool_matches": False, "evidence_matches": False}

    expected_tool = "classify_clip" if "interval" in case else "scan_recording"
    return {
        "answer": answer,
        "steps": steps,
        "windows": windows,
        "windows_returned": len(windows),
        "elapsed_ms": round(elapsed, 2),
        "first_tool_matches": bool(steps) and steps[0] == (expected_tool, "success"),
        "evidence_matches": evidence_matches(windows, expected),
    }


def summarize_local(results):
    comparisons = [row["local"]["comparison"] for row in results if "comparison" in row["local"]]
    return {
        "scenarios_with_matching_evidence": sum(row["local"]["evidence_matches"] for row in results),
        "interval_scenarios": len(comparisons),
        "clip_windows": sum(row["clip_windows"] for row in comparisons),
        "scan_windows": sum(row["scan_windows"] for row in comparisons),
        "clip_cnn_windows": sum(row["clip_cnn_windows"] for row in comparisons),
        "scan_cnn_windows": sum(row["scan_cnn_windows"] for row in comparisons),
        "clip_median_ms": round(median(row["clip_ms"] for row in comparisons), 2),
        "scan_median_ms": round(median(row["scan_ms"] for row in comparisons), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Папка UrbanSound8K с подпапкой audio")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "demo", help="Куда записать WAV и JSON")
    parser.add_argument("--live", action="store_true", help="Дополнительно проверить реальные вызовы GigaChat")
    args = parser.parse_args()
    if args.live and not (os.getenv("GIGACHAT_CREDENTIALS") or os.getenv("GIGACHAT_ACCESS_TOKEN")):
        parser.error("Для --live задайте ключ или токен GigaChat в окружении.")

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

    from audio import AudioAnalyzer

    spec = json.loads((PROJECT / "evaluation_cases.json").read_text(encoding="utf-8"))
    settings = json.loads((PROJECT / "model" / "settings.json").read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recordings = {}
    try:
        for name, clips in spec["recordings"].items():
            wav = args.output_dir / f"{name}.wav"
            prepare_recording(args.dataset, wav, clips, settings["sample_rate"], settings["test_fold"])
            recordings[name] = AudioAnalyzer(wav)
            recordings[name].scan_recording()
    except ValueError as error:
        parser.error(str(error))

    results = []
    for case in spec["cases"]:
        name = case["recording"]
        expected = expected_windows(spec["recordings"][name], case.get("interval"))
        local = evaluate_local(case, recordings[name], expected)
        results.append({**case, "expected_windows": expected, "local": local})
        print(f"{case['id']}: локальные окна {'совпали' if local['evidence_matches'] else 'разошлись'}")

    summary = summarize_local(results)
    report = {"local_summary": summary, "cases": results}
    local_path = args.output_dir / "results_local.json"
    local_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Локальные окна совпали в {summary['scenarios_with_matching_evidence']} из {len(results)} сценариев.")
    print(f"Для вопросов об интервале обработано {summary['clip_windows']} окон вместо {summary['scan_windows']}.")
    print(f"Медиана локального времени: {summary['clip_median_ms']} мс и {summary['scan_median_ms']} мс.")
    print(f"Локальный отчёт: {local_path.resolve()}")

    if args.live:
        from gigachat.exceptions import GigaChatException
        from httpx import HTTPError

        from agent import create_chat_model

        model = create_chat_model()
        stopped_by = None
        for row in results:
            try:
                row["live"] = evaluate_live(row, model, recordings[row["recording"]], row["expected_windows"])
            except (GigaChatException, HTTPError) as error:
                stopped_by = type(error).__name__
                print(f"Прогон остановлен на {row['id']} из-за ошибки GigaChat ({stopped_by}).")
                break
            print(f"{row['id']}: {row['live'].get('answer') or row['live'].get('error') or 'пустой ответ'}")

        completed = [row["live"] for row in results if "live" in row]
        live_summary = {
            "scenarios_completed": len(completed),
            "scenarios_with_matching_first_tool": sum(row["first_tool_matches"] for row in completed),
            "scenarios_with_matching_evidence": sum(row["evidence_matches"] for row in completed),
        }
        live_path = args.output_dir / "results_live.json"
        live_path.write_text(
            json.dumps(
                {**report, "live_summary": live_summary, "stopped_by": stopped_by},
                ensure_ascii=False, indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        print(f"Подходящий первый инструмент: {live_summary['scenarios_with_matching_first_tool']} из {len(completed)}.")
        print(f"Опорные окна совпали: {live_summary['scenarios_with_matching_evidence']} из {len(completed)}.")
        print(f"Отчёт GigaChat: {live_path.resolve()}")
        return 1 if stopped_by else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
