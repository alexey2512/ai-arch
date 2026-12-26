"""Поиск по одному вопросу или оценка на полном наборе."""

import argparse
import csv
import json

from HW1.search import ROOT, Index, digest

TYPES = ["local", "hierarchical", "cross-reference"]
OUT = ROOT / "results"


def questions(nodes):
    # В таблице одна строка на вопрос. Столбцы разделены табуляцией.
    with open(ROOT / "data/questions.tsv", encoding="utf-8") as file:
        items = list(csv.DictReader(file, delimiter="\t"))

    ids = set()
    texts = set()
    counts = dict.fromkeys(TYPES, 0)

    for item in items:
        if item["id"] in ids or item["query"] in texts:
            raise ValueError("Повторяется вопрос " + item["id"])
        ids.add(item["id"])
        texts.add(item["query"])
        if item["type"] not in counts:
            raise ValueError("Неизвестный тип вопроса " + item["type"])
        counts[item["type"]] += 1

        # В gold заранее записаны номера подходящих разделов.
        # Вопрос может иметь несколько правильных ответов, например «4.9|4.9.1».
        item["gold"] = item["gold"].split("|")
        for section in item["gold"]:
            if section not in nodes:
                raise ValueError("Нет такого раздела " + section)

    for group in TYPES:
        if counts[group] != 10:
            raise ValueError("Нужно 10 вопросов в группе " + group)
    return items


def metrics(ranking, gold):
    # Смотрим только первые десять мест. Достаточно одного правильного ответа.
    position = 0
    for section in ranking[:10]:
        position += 1
        if section in gold:
            hit = 0
            if position <= 5:
                hit = 1

            # За первое место получим 1, за второе 0.5, за седьмое 1/7.
            return hit, 1 / position

    # Нужного раздела в десятке нет.
    return 0, 0.0


def evaluate(index):
    rows = []
    for item in questions(index.nodes):
        # В поиск передаём только текст вопроса. Правильные ответы используются
        # после поиска, когда порядок разделов уже известен.
        results = index.search_one(item["query"])
        for method, ranking in results.items():
            hit, rr = metrics(ranking, item["gold"])
            rows.append({
                "id": item["id"],
                "type": item["type"],
                "method": method,
                "gold": "|".join(item["gold"]),
                "top10": " ".join(ranking[:10]),
                "hit5": hit,
                "rr10": rr,
            })
    return rows


def report(rows):
    lines = ["| Группа | N | Метод | Hit@5 | MRR@10 |", "|---|---:|---|---:|---:|"]

    # Считаем среднее сначала по всем вопросам, затем отдельно по каждому типу.
    for group in ["all"] + TYPES:
        for method in ("baseline", "structure"):
            count = 0
            hits = 0
            total_rr = 0
            for row in rows:
                if row["method"] != method:
                    continue
                if group != "all" and row["type"] != group:
                    continue
                count += 1
                hits += row["hit5"]
                total_rr += row["rr10"]

            hit_rate = hits / count
            mrr = total_rr / count
            lines.append(f"| {group} | {count} | {method} | {hit_rate:.4f} | {mrr:.4f} |")

    return "\n".join(lines) + "\n"


def save_json(filename, data):
    text = json.dumps(data, ensure_ascii=False, indent=2)
    (OUT / filename).write_text(text + "\n", encoding="utf-8", newline="\n")


def export(index):
    rows = evaluate(index)
    OUT.mkdir(exist_ok=True)

    # Все 60 выдач пригодятся в ДЗ 2 для сравнения с ответами сервера.
    columns = ["id", "type", "method", "gold", "top10", "hit5", "rr10"]
    with open(OUT / "rankings.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    table = report(rows)
    print(table)
    (OUT / "metrics.md").write_text(table, encoding="utf-8", newline="\n")

    # В каталоге достаточно названия, родителя и адреса каждого раздела.
    catalog = {}
    for number, section in index.nodes.items():
        catalog[number] = section.copy()
        del catalog[number]["body"]
    save_json("sections.json", catalog)
    save_json("chunk_sections.json", index.mapping)

    # По этим контрольным суммам тесты проверяют, что исходные файлы не менялись.
    files = sorted((ROOT / "data/source").glob("*.html"))
    files.append(ROOT / "data/questions.tsv")
    with open(OUT / "inputs.sha256", "w", encoding="utf-8", newline="\n") as file:
        for path in files:
            name = path.relative_to(ROOT).as_posix()
            file.write(f"{digest(path)}  {name}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", help="Вопрос на английском")
    parser.add_argument("--rebuild", action="store_true", help="Пересчитать векторы")
    args = parser.parse_args()

    index = Index(rebuild=args.rebuild)
    if args.query:
        # Режим одного вопроса. Выводим первые 10 разделов каждого метода.
        results = index.search_one(args.query)
        for method, ranking in results.items():
            print(method)
            for position, number in enumerate(ranking[:10], 1):
                title = index.nodes[number]["title"]
                print(f" {position:2}. {number:<10} {title}")
    else:
        # Без --query проверяем оба метода на всех 30 вопросах.
        export(index)


if __name__ == "__main__":
    main()
