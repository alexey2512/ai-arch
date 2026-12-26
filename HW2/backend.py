"""Связь между MCP и поиском из ДЗ 1."""

from HW2.jobs import JobError


class PythonTutorial:
    def __init__(self):
        self.index = None

    def search(self, request):
        if self.index is None:
            # Загружаем модель при первом поиске в рабочем потоке.
            # До этого сервер уже может показать инструменты и выдать номер задачи.
            from HW1.search import Index
            self.index = Index()

        # Вопрос проверен по числу символов. У модели свой лимит в токенах.
        tokens = self.index.encoder.tokens(request.query)
        if len(tokens) > 254:
            raise JobError("query_too_long")

        # Здесь вызываем тот же поиск, что и в ДЗ 1.
        rankings = self.index.search_one(request.query)
        results = {}
        for method, sections in rankings.items():
            # Оба списка уже посчитаны. Отдаём только запрошенные методы.
            if request.method != "both" and request.method != method:
                continue

            # Для каждого номера находим в учебнике заголовок и ссылку.
            hits = []
            for position, number in enumerate(sections[:request.top_k], 1):
                section = self.index.nodes[number]
                hits.append({
                    "rank": position,
                    "section_id": number,
                    "title": section["title"],
                    "url": section["url"],
                })
            results[method] = hits
        return results
