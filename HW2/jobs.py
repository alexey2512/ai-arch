"""Очередь поиска. Читай по порядку submit → work → _finish."""

import asyncio
import hashlib
import logging
import secrets
from time import monotonic
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

LOG = logging.getLogger("search.jobs")


# Эти классы описывают, какие поля клиент может прислать серверу.
# Pydantic проверяет типы и по тем же правилам строит описание для MCP.
class StrictInput(BaseModel):
    # Запрещаем неизвестные поля, подмену типов и изменение проверенных данных.
    # Например, top_k должен быть числом 3, строка "3" не подойдёт.
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Search(StrictInput):
    query: str = Field(min_length=1, max_length=512, description="English question about Python")
    method: Literal["baseline", "structure", "both"] = "both"
    top_k: int = Field(default=5, ge=1, le=10)

    # Клиент может дать запросу ключ, чтобы повторно получить тот же талон.
    # Разрешены 1–64 латинские буквы, цифры и символы . _ -
    request_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._-]{1,64}$")

    @field_validator("query")
    @classmethod
    def clean_query(cls, value):
        # Например, "   " проходит проверку длины, но искать здесь нечего.
        if not value.strip() or not value.isprintable():
            raise ValueError("Нужен вопрос в одну строку")
        return value.strip()


class Ticket(StrictInput):
    # Сервер выдаёт случайный номер в виде 32 шестнадцатеричных символов.
    job_id: str = Field(pattern=r"^[a-f0-9]{32}$")


class JobError(Exception):
    """Короткий код ошибки, который разрешено показать клиенту."""


class Job:
    """Одна запись в памяти сервера."""

    def __init__(self, fingerprint, deadline):
        self.job_id = secrets.token_hex(16)  # Номер для клиента.
        self.trace_id = secrets.token_hex(8)  # Номер для поиска событий в журнале.
        self.fingerprint = fingerprint
        self.deadline = deadline
        self.status = "pending"
        self.results = None
        self.error = None
        self.finished_at = None

    def response(self, include_result=False):
        # Пока поиск идёт, клиенту достаточно номера и состояния.
        data = {
            "job_id": self.job_id,
            "trace_id": self.trace_id,
            "status": self.status,
        }
        if self.error:
            data["error"] = self.error
        if include_result and self.status == "done":
            data["results"] = self.results
        return data


class Jobs:
    def __init__(self, backend, capacity=8, max_records=128, ttl=600, timeout=300, clock=monotonic):
        # backend выполняет поиск по учебнику. В тестах вместо него даём простую функцию.
        self.backend = backend
        self.queue = asyncio.Queue(maxsize=capacity)
        self.records = {}  # job_id → задача
        self.keys = {}     # request_id → job_id
        self.max_records = max_records  # Лимит всех записей, включая готовые.
        self.timeout = timeout          # Секунды от создания до завершения.
        self.ttl = ttl                  # Сколько секунд хранить готовый ответ.
        self.clock = clock              # В тестах можно перевести время вперёд.

    def submit(self, request):
        self._expire()

        # По отпечатку всех полей узнаём, одинаковые ли запросы, даже если
        # в них изменилось только top_k. Хранить сам вопрос после поиска не нужно.
        text = request.model_dump_json()
        fingerprint = hashlib.sha256(text.encode()).digest()
        key = request.request_id

        # Повтор уже принятой заявки не занимает ещё одного места в очереди.
        if key in self.keys:
            job_id = self.keys[key]
            old_job = self.records[job_id]
            if old_job.fingerprint != fingerprint:
                raise JobError("request_conflict")
            return old_job.response()

        if self.queue.full() or len(self.records) >= self.max_records:
            raise JobError("busy")

        # Время в очереди тоже входит в лимит. От проверки ключа до записи нет
        # await, поэтому другой вызов в этом цикле событий не вклинится между ними.
        deadline = self.clock() + self.timeout
        job = Job(fingerprint, deadline)
        self.records[job.job_id] = job
        if key is not None:
            self.keys[key] = job.job_id

        # Здесь только ставим запрос в очередь. Клиент сразу получает номер.
        self.queue.put_nowait((job, request))
        LOG.info("trace_id=%s status=pending", job.trace_id)
        return job.response()

    async def work(self):
        # Один обработчик выполняет задания по очереди.
        while True:
            # Если очередь пустая, ждём и даём серверу принимать другие команды.
            job, request = await self.queue.get()
            try:
                self._expire()
                if job.finished_at is not None:
                    # Задание отменили или время вышло, пока оно ждало в очереди.
                    continue

                job.status = "running"
                LOG.info("trace_id=%s status=running", job.trace_id)

                # Поиск занимает процессор. В отдельном потоке он не мешает
                # серверу отвечать на запросы статуса и отмены.
                results = await asyncio.to_thread(self.backend, request)
                self._finish(job, "done", results=results)
            except JobError as error:
                self._finish(job, "failed", error=str(error))
            except Exception:
                # Внутреннее исключение может содержать пути к файлам или текст вопроса.
                self._finish(job, "failed", error="search_failed")
            finally:
                # Каждому get() соответствует task_done(), даже при ошибке или continue.
                self.queue.task_done()
                del request

    def _finish(self, job, status, results=None, error=None):
        # Отмена могла прийти раньше, чем поток вернул ответ. Сохраняем первый итог.
        if job.finished_at is not None:
            return

        # За время расчёта мог истечь срок, даже если клиент не спрашивал статус.
        now = self.clock()
        if now >= job.deadline:
            status = "failed"
            error = "timeout"
            results = None

        job.status = status
        job.results = results
        job.error = error
        job.finished_at = now
        LOG.info("trace_id=%s status=%s error=%s", job.trace_id, status, error)

    def get(self, job_id):
        self._expire()
        if job_id not in self.records:
            raise JobError("not_found")
        return self.records[job_id]

    def cancel(self, job_id):
        # Если расчёт уже начался, поток может доработать до конца.
        # Благодаря проверке в _finish его результат не заменит отмену.
        job = self.get(job_id)
        self._finish(job, "cancelled")
        return job.response()

    def _expire(self):
        # Проверяем сроки при обращении к списку задач. Отдельного таймера нет.
        now = self.clock()
        for job_id in list(self.records):
            job = self.records[job_id]
            if job.finished_at is None:
                if now >= job.deadline:
                    self._finish(job, "failed", error="timeout")
            elif now - job.finished_at >= self.ttl:
                del self.records[job_id]

        # После удаления старой записи её ключ повтора можно использовать заново.
        for key in list(self.keys):
            job_id = self.keys[key]
            if job_id not in self.records:
                del self.keys[key]
