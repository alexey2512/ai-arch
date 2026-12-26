"""Поиск по разделам учебника Python."""

import hashlib
import math
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from filelock import FileLock
from lxml import html
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "source"
MODEL = ROOT / ".model"
CHAPTERS = ["controlflow", "datastructures", "modules", "inputoutput",
            "errors", "classes", "stdlib", "stdlib2"]
WINDOW = 160


class Index:
    def __init__(self, rebuild=False):
        # ДЗ 1 и все процессы MCP используют одну папку с моделью.
        # Блокировка не даёт двум запускам одновременно записать один и тот же файл.
        MODEL.mkdir(exist_ok=True)
        with FileLock(MODEL / "build.lock", timeout=240):
            if rebuild:
                for path in MODEL.glob("*.npy"):
                    path.unlink()
            self.build()

    def build(self):
        # Учебник один и тот же для всех вопросов. Готовим его один раз.
        self.nodes = sections()
        self.encoder = Encoder()
        self.mapping = {}
        self.vectors = {}

        # У каждого метода свой список фрагментов. Для каждого фрагмента храним
        # его вектор и номера разделов, из которых взят текст.
        data = chunks(self.nodes, self.encoder)
        for method in data:
            texts = []
            self.mapping[method] = []
            for tokens, owners in data[method]:
                texts.append(tokens)
                self.mapping[method].append(owners)

            self.vectors[method] = load_vectors(method, texts, self.encoder)

    def search_one(self, question):
        # Один вопрос превращается в один список из 384 чисел.
        tokens = self.encoder.tokens(question)
        question_vector = self.encoder.encode(tokens)

        results = {}
        for method in self.vectors:
            # Сравниваем вопрос с каждым фрагментом учебника по очереди.
            scores = []
            for fragment_vector in self.vectors[method]:
                score = similarity(question_vector, fragment_vector)
                scores.append(score)

            # Пользователю нужны номера разделов. У одного раздела
            # может быть несколько фрагментов, поэтому дальше объединяем их.
            owners = self.mapping[method]
            use_tree = method == "structure"
            results[method] = rank(self.nodes, owners, scores, use_tree)

        return results

    def search(self, queries):
        results = []
        for question in queries:
            results.append(self.search_one(question))
        return results


def similarity(first, second):
    # Векторы уже поделены на свою длину в encode().
    # Чтобы получить косинусное сходство, перемножаем соответствующие
    # числа и складываем. Например, [1, 0] и [0.6, 0.8] дадут 0.6.
    total = 0.0
    for i in range(len(first)):
        total += first[i] * second[i]
    return total


def rank(nodes, mapping, similarities, structured=False):
    # Сначала у каждого раздела нет ни одного совпадения.
    best_score = {}
    best_count = {}
    for section in nodes:
        best_score[section] = float("-inf")
        best_count[section] = 0

    for i in range(len(mapping)):
        score = similarities[i]
        # Например, mapping[i] = {"6.1": 83, "6.1.1": 77}.
        # Эти разделы попали в одно окно и получают одинаковую оценку окна.
        for section, count in mapping[i].items():
            if score > best_score[section]:
                best_score[section] = score
                best_count[section] = count
            elif score == best_score[section]:
                best_count[section] = max(best_count[section], count)

    if structured:
        best_score = aggregate(nodes, best_score)

    # Собираем выдачу по одному месту, как в сортировке выбором.
    # Разделов всего 108, поэтому можно каждый раз просматривать оставшиеся.
    remaining = list(nodes)
    order = []
    while remaining:
        first = remaining[0]
        for section in remaining:
            if best_score[section] > best_score[first]:
                first = section
            elif best_score[section] == best_score[first]:
                # При равных баллах побеждает тот, кто занял больше места в окне.
                # Если совпало и это число, оставляем первого по порядку в учебнике.
                if best_count[section] > best_count[first]:
                    first = section
        order.append(first)
        remaining.remove(first)
    return order


def aggregate(nodes, direct):
    # Если несколько подразделов подходят к вопросу, полезно показать и общий раздел.
    scores = direct.copy()

    # В учебнике родители идут перед детьми. Идём с конца, чтобы дети
    # уже получили итоговые оценки к моменту обработки родителя.
    for parent in reversed(nodes):
        child_scores = []
        for section in nodes:
            if nodes[section]["parent"] == parent:
                child_scores.append(scores[section])

        if not child_scores:
            continue

        # Берём 85% балла лучшего ребёнка и 10% второго, если он есть
        # и его оценка положительна. Остальные дети не добавляют баллов.
        child_scores.sort(reverse=True)
        from_children = 0.85 * child_scores[0]
        if len(child_scores) >= 2 and child_scores[1] > 0:
            from_children += 0.10 * child_scores[1]

        # Пример для детей с баллами 0.8 и 0.5 — получаем 0.68 + 0.05 = 0.73.
        # Родитель с баллом 0.2 поднимется до 0.73, а с баллом 0.9 останется на 0.9.
        if from_children > scores[parent]:
            scores[parent] = from_children

    return scores


def chunks(nodes, encoder):
    # Заголовок и собственный текст раздела одинаковы в двух экспериментах.
    texts = {}
    for section, node in nodes.items():
        text = node["title"] + ". " + node["body"]
        texts[section] = encoder.tokens(text)

    return {
        "baseline": flat_chunks(texts),
        "structure": tree_chunks(texts, nodes, encoder),
    }


def flat_chunks(texts):
    # Склеиваем весь учебник. Для каждого токена запоминаем, откуда он взялся.
    tokens = []
    owners = []
    for section in texts:
        for token in texts[section]:
            tokens.append(token)
            owners.append(section)

    result = []
    for start in range(0, len(tokens), WINDOW):
        end = start + WINDOW
        # В одном окне могут встретиться конец раздела и начало следующего.
        # Считаем, сколько токенов принадлежит каждому из них.
        counts = {}
        for section in owners[start:end]:
            if section not in counts:
                counts[section] = 0
            counts[section] += 1

        result.append((tokens[start:end], counts))
    return result


def tree_chunks(texts, nodes, encoder):
    result = []
    for section in texts:
        # Из 6.1.1 поднимаемся в 6.1, потом в 6. Разворачиваем названия,
        # чтобы путь начинался с главы, как в оглавлении.
        titles = []
        current = section
        while current is not None:
            titles.append(nodes[current]["title"])
            current = nodes[current]["parent"]
        titles.reverse()
        prefix = encoder.tokens(" / ".join(titles) + ": ")

        # Заново начинаем нарезку в каждом разделе. В каждом куске есть
        # путь для контекста, но при подсчёте размера окна учитываем только текст.
        tokens = texts[section]
        for start in range(0, len(tokens), WINDOW):
            part = tokens[start:start + WINDOW]
            result.append((prefix + part, {section: len(part)}))
    return result


def sections():
    # Читаем сохранённые HTML-страницы в том же порядке, что и в учебнике.
    nodes = {}
    for name in CHAPTERS:
        path = SOURCE / (name + ".html")
        parser = html.HTMLParser(encoding="utf-8", no_network=True)
        page = html.parse(str(path), parser)

        # Убираем служебные ссылки со значком ¶ рядом с заголовками.
        for link in page.xpath('//a[@class="headerlink"]'):
            link.drop_tree()

        ids = {}
        for section in page.iter("section"):
            # Из «6.1.1. Executing modules as scripts» выделяем номер и название.
            heading = section.xpath("./h1|./h2|./h3|./h4|./h5|./h6")[0]
            number, title = heading.text_content().strip().split(" ", 1)
            number = number.rstrip(".")

            # Номер внешнего HTML-элемента уже известен. У самой главы родителя нет.
            parent = ids.get(section.getparent())
            expected_parent = None
            if "." in number:
                expected_parent = number.rsplit(".", 1)[0]
            if number in nodes or parent != expected_parent:
                raise ValueError(f"Invalid heading hierarchy at {number}")
            ids[section] = number

            # Вложенные разделы обработаем отдельно, иначе текст детей
            # попадёт в индекс ещё раз как часть родительского раздела.
            parts = []
            for element in section:
                if element == heading or element.tag == "section":
                    continue
                if isinstance(element.tag, str):
                    parts.append(element.text_content())

            # split и join заменяют переносы строк и лишние пробелы одним пробелом.
            body = " ".join(parts)
            nodes[number] = {
                "title": title,
                "parent": parent,
                "body": " ".join(body.split()),
                "url": f"https://docs.python.org/3.12/tutorial/{path.name}#{section.get('id')}",
            }
    return nodes


# Ниже — работа с готовой моделью MiniLM и файлами на диске.
# Для понимания поиска достаточно знать, что encode возвращает список чисел.

class Encoder:
    def __init__(self):
        weights()
        self.tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(MODEL / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def tokens(self, text):
        # Токен — слово или его часть. Возвращаем их номера в словаре модели.
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def encode(self, tokens):
        # Обрабатываем один текст за раз. Модель ожидает до 256 позиций.
        # 101 и 102 — специальные номера начала и конца текста у этой модели.
        if len(tokens) > 254:
            raise ValueError("Input exceeds 254 wordpieces")
        ids = [101] + tokens + [102]

        # Все позиции заняты, поэтому маска состоит из единиц.
        # Нули в token_type_ids означают, что весь текст — один сегмент.
        inputs = {
            "input_ids": [ids],
            "attention_mask": [[1] * len(ids)],
            "token_type_ids": [[0] * len(ids)],
        }
        outputs = self.session.run(None, inputs)
        # Первый выход модели содержит векторы по текстам. Мы подали один текст.
        token_vectors = outputs[0][0]

        # Усредняем векторы всех позиций. NumPy складывает векторы по координатам.
        vector = np.zeros(384)
        for token_vector in token_vectors:
            vector += token_vector
        vector = vector / len(token_vectors)

        # Делим на длину, чтобы при сравнении имело значение направление.
        length_squared = 0.0
        for value in vector:
            length_squared += value * value
        length = math.sqrt(length_squared)
        return (vector / length).tolist()


def load_vectors(method, texts, encoder):
    # Имя кэша меняется при смене модели или токенов. Это позволяет при следующем
    # запуске загрузить готовые векторы и считать заново только вектор вопроса.
    cache_key = FILES["onnx/model.onnx"] + repr(texts)
    fingerprint = hashlib.sha256(cache_key.encode()).hexdigest()
    path = MODEL / f"{method}-{fingerprint}.npy"
    if path.exists():
        return np.load(path, allow_pickle=False).tolist()

    vectors = []
    for tokens in texts:
        vectors.append(encoder.encode(tokens))
    np.save(path, vectors)
    return vectors


# Фиксируем версию MiniLM и контрольные суммы. Иначе после обновления модели
# повторный эксперимент мог бы дать другую выдачу на тех же текстах.
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
BASE = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REV}/"
FILES = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(remote, path, expected):
    """Докачиваем прерванную загрузку и проверяем контрольную сумму."""
    # Незавершённую загрузку храним отдельно. Только проверенный файл получит имя модели.
    tmp = path.with_suffix(".part")
    for attempt in range(3):
        offset = tmp.stat().st_size if tmp.exists() else 0
        request = urllib.request.Request(BASE + remote)
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                # HTTP 206 означает, что сервер прислал запрошенный хвост файла.
                # При полном ответе (200) начинаем заново, иначе начало запишется дважды.
                resume = response.status == 206 and offset > 0
                with tmp.open("ab" if resume else "wb") as out:
                    shutil.copyfileobj(response, out)
            if digest(tmp) == expected:
                tmp.replace(path)
                return
            tmp.unlink()
            raise OSError(f"Checksum mismatch for {remote}")
        except OSError as exc:
            # Если сервер отверг диапазон байтов (416), повторим загрузку с нуля.
            if getattr(exc, "code", None) == 416:
                tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def weights():
    for remote, expected in FILES.items():
        path = MODEL / Path(remote).name
        if not path.exists():
            download(remote, path, expected)
        if digest(path) != expected:
            raise ValueError(f"Remove the damaged file {path} and retry")
