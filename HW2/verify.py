"""Сравниваем ответы MCP с результатами ДЗ 1 для всех 30 вопросов."""

import asyncio
import csv
from pathlib import Path

from HW2.demo import call, connect, wait_result

ROOT = Path(__file__).resolve().parent.parent / "HW1"


def rows(relative_path, delimiter=","):
    with open(ROOT / relative_path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter=delimiter))


async def verify():
    # Ожидаем по две выдачи на вопрос. Порядок разделов важен.
    expected = {}
    for row in rows("results/rankings.csv"):
        key = (row["id"], row["method"])
        expected[key] = row["top10"].split()

    questions = rows("data/questions.tsv", "\t")
    if len(questions) != 30 or len(expected) != 60:
        raise AssertionError("Неполный набор данных ДЗ 1")

    async with connect() as client:
        for start in range(0, len(questions), 5):
            # Запускаем пять задач подряд. Сразу получаем их номера,
            # результаты будем забирать отдельно, когда все пять отправлены.
            tickets = {}
            for question in questions[start:start + 5]:
                number = question["id"]
                ticket = await call(
                    client, "start_search", query=question["query"],
                    request_id=number, method="both", top_k=10,
                )
                tickets[number] = ticket["job_id"]

            for number, job_id in tickets.items():
                job = await wait_result(client, job_id)
                if job["status"] != "done":
                    raise AssertionError(job)

                for method in ("baseline", "structure"):
                    actual = []
                    for hit in job["results"][method]:
                        actual.append(hit["section_id"])

                    key = (number, method)
                    if actual != expected[key]:
                        raise AssertionError((key, actual, expected[key]))
                    del expected[key]

            print(f"{start + 5}/30 questions checked")

    if expected:
        raise AssertionError("Некоторые выдачи остались без проверки")
    print("OK: 60/60 top-10 rankings match HW1.")


if __name__ == "__main__":
    asyncio.run(verify())
