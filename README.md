# Поиск по Python Tutorial и MCP-сервер

- [ДЗ 1](HW1) сравнивает поиск по фрагментам фиксированной длины с поиском по дереву разделов на [30 вопросах](HW1/data/questions.tsv).
- [ДЗ 2](HW2) запускает тот же поиск через MCP. Клиент получает номер задачи, проверяет статус и забирает результат.

## Запуск

Проверено с Python 3.12 на CPU. Из корня репозитория создайте окружение командой `python -m venv .venv`.
Для активации в PowerShell выполните `.\.venv\Scripts\Activate.ps1`, в Linux или macOS — `source .venv/bin/activate`.

При первом поиске программа скачает [модель MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) и токенизатор (около 91 МБ) в `HW1/.model/`.

```sh
python -m pip install -r requirements.txt
python -m HW1.run
python -m HW2.demo
```

Первая работа пересчитывает [метрики](HW1/results/metrics.md) и [выдачу](HW1/results/rankings.csv).
[Методика и разбор ошибок](HW1/results/analysis.md) приведены отдельно.
Демонстрация ДЗ 2 сама запускает сервер через stdio. Для вопроса о запуске модуля первые разделы — `6.1` у baseline и `6.1.1` у structure.

## Проверка

```sh
python -m unittest -v
python -m HW2.verify
```

Ожидаются 14 пройденных тестов и совпадение всех 60 списков top-10.
Для своего вопроса используйте `python -m HW1.run --query "How does exception chaining work?"`.
