"""Запуск демо из командной строки."""

import argparse
import os
import sys
from pathlib import Path


def print_windows(windows):
    seen = set()
    for window in windows:
        start, end = window["start"], window["end"]
        if (start, end) in seen:
            continue
        seen.add((start, end))
        interval = f"{start:.2f}–{end:.2f} с"
        if window["label"] is None:
            print(f"{interval} | тишина")
            continue
        line = f"{interval} | {window['label']} {window['score']:.1%}"
        if window["needs_review"]:
            line += f" | проверить вручную, второй класс {window['alternative']} {window['alternative_score']:.1%}"
        print(line)


def main():
    parser = argparse.ArgumentParser(description="Агент для разбора городских звуков")
    parser.add_argument("wav", help="Путь к WAV-файлу")
    parser.add_argument("question", nargs="?", help="Вопрос об аудиозаписи")
    parser.add_argument("--offline", action="store_true", help="Показать предсказания CNN для всей записи")
    parser.add_argument("--model-dir", type=Path, help="Папка с весами CNN и настройками")
    args = parser.parse_args()
    if args.offline and args.question:
        parser.error("В локальном режиме укажите только WAV-файл и --offline.")
    if not args.offline:
        if not args.question or not args.question.strip():
            parser.error("Добавьте вопрос об аудиозаписи или параметр --offline.")
        if not (os.getenv("GIGACHAT_CREDENTIALS") or os.getenv("GIGACHAT_ACCESS_TOKEN")):
            parser.error("Задайте GIGACHAT_CREDENTIALS или GIGACHAT_ACCESS_TOKEN. Для запуска без ключа есть --offline.")

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

    from audio import AudioAnalyzer, MODEL_DIR

    try:
        analyzer = AudioAnalyzer(args.wav, args.model_dir or MODEL_DIR)
        if args.offline:
            print("Локальный анализ CNN")
            print_windows(analyzer.scan_recording())
            return 0

        from agent import analyze_request, create_chat_model

        model = create_chat_model()
        answer, steps, windows = analyze_request(model, analyzer, args.question)
        if answer:
            print(answer)
        print("\nВызовы инструментов")
        for name, status in steps:
            print(f"{name} ({status})")
        print("\nПредсказания классификатора")
        print_windows(windows)
        return 0
    except (ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    except Exception as error:
        if args.offline:
            raise
        print(f"Запрос не выполнен ({type(error).__name__}). Проверьте подключение, ключ и сертификат GigaChat.",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
