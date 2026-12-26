import csv
import json
import unittest
from collections import Counter
from urllib.parse import urljoin

from lxml import html

from HW1.run import OUT, metrics, questions
from HW1.search import ROOT, SOURCE, aggregate, digest, rank, sections


class Tests(unittest.TestCase):
    def test_metrics(self):
        # Буквы задают места. e — пятая, f — шестая, j — десятая, k — одиннадцатая.
        # Проверяем обе границы и случай, когда подходят сразу два раздела.
        order = list("abcdefghijk")
        self.assertEqual(metrics(order, {"e", "j"}), (1, 0.2))
        self.assertEqual(metrics(order, {"f"}), (0, 1/6))
        self.assertEqual(metrics(order, {"j"}), (0, 0.1))
        self.assertEqual(metrics(order, {"k"}), (0, 0))
        self.assertEqual(metrics([], {"a"}), (0, 0))

    def test_boundary_chunk_and_duplicate(self):
        # a и b делят окно с баллом 0.9. У b больше токенов, поэтому он выше.
        # Второе окно a со слабым баллом 0.7 не должно ни вытеснить 0.9, ни создать дубль.
        links = [{"a": 77, "b": 83}, {"a": 160}, {"c": 90}]
        nodes = {"a": {}, "b": {}, "c": {}}
        order = rank(nodes, links, [0.9, 0.7, 0.8])
        self.assertEqual(order, ["b", "a", "c"])

    def test_lift(self):
        # Дерево a → b → {c, d}. Сначала b получает поддержку двух детей,
        # затем a получает уже обновлённый балл b. Лист c сохраняет собственный.
        tree = {
            "a": {"parent": None},
            "b": {"parent": "a"},
            "c": {"parent": "b"},
            "d": {"parent": "b"},
        }
        scores = aggregate(tree, {"a": 0.2, "b": 0.1, "c": 0.8, "d": 0.5})
        self.assertAlmostEqual(scores["b"], 0.73)
        self.assertAlmostEqual(scores["a"], 0.6205)
        self.assertEqual(scores["c"], 0.8)

    def test_inputs(self):
        # Если изменились исходные данные, сравнивать старый отчёт с новым запуском рискованно.
        for line in (OUT / "inputs.sha256").read_text().splitlines():
            checksum, name = line.split("  ")
            self.assertEqual(digest(ROOT / name), checksum)

    def test_mapping(self):
        chunks = json.loads((OUT / "chunk_sections.json").read_text())
        nodes = sections()
        totals = []
        for method, rows in chunks.items():
            counts = Counter()
            for i, row in enumerate(rows):
                # Считаем вклад каждого раздела во все окна. Добавленные пути заголовков
                # не входят в эти числа, поэтому итог по двум нарезкам должен совпасть.
                counts.update(row)
                if method == "structure":
                    self.assertEqual(len(row), 1)
                elif i < len(rows) - 1:
                    self.assertEqual(sum(row.values()), 160)
            self.assertEqual(set(counts), set(nodes))
            totals.append(counts)
        self.assertEqual(totals[0], totals[1])

    def test_gold_links(self):
        # Проверяем разметку вопросов со ссылками по сохранённому HTML.
        # Для каждого вопроса в origins указан раздел, где встречается подсказка.
        nodes = sections()
        refs = []
        for question in questions(nodes):
            if question["type"] == "cross-reference":
                refs.append(question)
        origins = ["4.1", "4.3", "4.5", "4.8", "4.9.4", "5.1.4", "5.4", "6", "6.1.2", "9.3.5"]
        for q, key in zip(refs, origins, strict=True):
            url, anchor = nodes[key]["url"].split("#")
            src = html.parse(str(SOURCE / url.split("/")[-1]))
            origin = src.xpath("//section[@id=$id]", id=anchor)[0]
            # Учитываем только ссылки самого раздела. Ссылка внутри его ребёнка
            # не доказывает, что из родительского текста можно перейти к ответу.
            links = []
            for link in origin.xpath(".//a[@href]"):
                owner = link.xpath("ancestor::section[1]")[0]
                if owner == origin:
                    links.append(urljoin(url, link.get("href")))
            dest, target = nodes[q["gold"][0]]["url"].split("#")
            page = html.parse(str(SOURCE / dest.split("/")[-1]))
            section = page.xpath("//section[@id=$id]", id=target)[0]
            # Ссылка может вести и на дополнительный якорь в начале нужного раздела.
            anchors = [target] + section.xpath("./span/@id")
            found = False
            for anchor in anchors:
                if dest + "#" + anchor in links:
                    found = True
                    break
            self.assertTrue(found, q["id"])

    def test_saved_predictions(self):
        # Проверяем сохранённый отчёт без запуска модели. Из номеров в top10 заново
        # вычисляем метрики, а через seen ловим пропуски и повторные строки.
        nodes = sections()
        truth = {}
        expected = set()
        for question in questions(nodes):
            number = question["id"]
            truth[number] = question["gold"]
            expected.add((number, "baseline"))
            expected.add((number, "structure"))
        seen = set()
        with (OUT / "rankings.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = r["id"], r["method"]
                self.assertNotIn(key, seen)
                seen.add(key)
                gold = truth[r["id"]]
                top = r["top10"].split()
                self.assertEqual(len(set(top)), 10)
                self.assertTrue(set(top) <= nodes.keys())
                self.assertEqual(metrics(top, gold), (int(r["hit5"]), float(r["rr10"])))
        self.assertEqual(seen, expected)


if __name__ == "__main__":
    unittest.main()
