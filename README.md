# Классификация городских звуков

CNN распознаёт десять классов по мел-спектрограммам. Агент на GigaChat и LangGraph решает, вызвать эту сеть для одного интервала или проверить всю запись. WAV обрабатывается локально. В выводе видны таймкоды и вызовы инструментов.

## Запуск

Нужны Python 3.12 и WAV длиной до двух минут. Готовые веса лежат в `model/`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py .\recording.wav --offline
```

Для запуска с агентом задай `GIGACHAT_CREDENTIALS` в окружении. Путь к корневому сертификату можно передать через `GIGACHAT_CA_BUNDLE_FILE`. [Настройка сертификата](https://developers.sber.ru/docs/ru/gigachat/certificates)

```powershell
.\.venv\Scripts\python.exe main.py .\recording.wav "Где слышна сирена?"
```

## Обучение и проверка

`train.py` обучает CNN с нуля на UrbanSound8K. Группы 1–8 идут в обучение, 9 в валидацию, 10 в тест. Новые веса сохраняются в `training/`. Их можно использовать с параметром `--model-dir .\training`. `evaluate.py` собирает две демо-записи и проверяет [сценарии агента](evaluation_cases.json).

```powershell
.\.venv\Scripts\python.exe train.py "C:\data\UrbanSound8K"
.\.venv\Scripts\python.exe evaluate.py "C:\data\UrbanSound8K" --live
.\.venv\Scripts\python.exe -m unittest -v test_agent
```

В исходной проверке CNN средние по десяти тестовым группам составили **73,15% accuracy** и **0,7448 macro F1**. В демо агент сразу выбрал нужный инструмент в **12 из 12 сценариев**, медиана ответа составила **0,87 с**. В отдельных ответах GigaChat просил переслушать тишину или округлял оценки CNN.

Данные для CNN взяты из [UrbanSound8K](https://zenodo.org/records/1203745) (CC BY-NC 4.0). [Статья авторов датасета](https://doi.org/10.1145/2647868.2655045).
