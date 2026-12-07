# Журнал событий АСУ ТП

Сервис собирает события одной HMI за пять минут, считает восемь признаков и сохраняет два решения: градиентного бустинга и правила «четыре отказа или больше». По идентификатору окна доступны исходные строки. Повтор события с тем же номером учитывается один раз. В расчёт попадают завершённые окна.

## Локальный запуск

Из папки проекта в PowerShell. Нужны Python 3.13 и Git. Если проект распакован из ZIP, создайте локальный репозиторий командой `git init -b main`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:DVC_SITE_CACHE_DIR = Join-Path (Get-Location) '.dvc-site'
$env:DVC_NO_ANALYTICS = '1'
$env:DO_NOT_TRACK = '1'
$env:MLFLOW_ENABLE_TELEMETRY = 'false'
python -m dvc repro
python verify.py
python -m uvicorn service:app --host 127.0.0.1 --port 8080
```

DVC запускает генерацию, подготовку, подбор, тест и отчёт о дрейфе. Отчёты и модель сохраняются в `results`. MLflow ведёт журнал в локальной SQLite. Окно для показа можно передать вторым терминалом.

```powershell
python demo.py --run defence | ForEach-Object {
  Invoke-RestMethod -Uri http://127.0.0.1:8080/events -Method Post -ContentType application/json -Body $_
}
```

Панель открывается по адресу `http://127.0.0.1:8080/`. Ещё один прогон можно начать с другим значением `--run`.

## Контейнерный прогон

Сервис доступен на localhost:18081, n8n на localhost:15679, Grafana на localhost:13001. В Compose используется отдельный проект `asutp-journal`.

```powershell
docker compose up -d --build
docker compose exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server kafka:9092 --create --if-not-exists --topic journal-events --partitions 1 --replication-factor 1
```

В n8n импортируйте `deploy/n8n/journal.json`. Укажите для Kafka Trigger брокер `kafka:9092` без SSL и SASL во внутренней сети Compose. Опубликуйте сценарий и отправьте окно.

```powershell
python demo.py --run defence | docker compose exec -T kafka /opt/kafka/bin/kafka-console-producer.sh --bootstrap-server kafka:9092 --topic journal-events
```

Для дрейфа повторите команду, добавляя после `--run defence` сначала `--drift control`, затем `--drift changed`. Дождитесь закрытия 160 окон каждой серии. Сервис публикует расстояние Дженсена — Шеннона. Grafana читает метрики через Prometheus. Два отчёта Evidently лежат в `results`.

## Формат сообщения

Одна запись Kafka содержит `window`, `station`, `index`, `total`, `second`, `role`, `event` и, для отдельной серии дрейфа, `series`. Номер записи начинается с нуля, время в пределах окна — от 0 до 299 секунд. Отправитель сообщает число записей при воспроизведении уже закрытого интервала. SQLite закрывает окно после получения всех разных номеров.
