"""Проверки очереди и двух независимых клиентов MCP."""
import asyncio
import threading
import unittest

from HW2.demo import EXAMPLE, call, connect, wait_result
from HW2.jobs import JobError, Jobs, Search


class QueueTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # В тестах со сроками двигаем эти часы сами, чтобы не ждать минуты в реальном времени.
        self.now = 0
        self.request = Search(query=EXAMPLE, request_id="first")

    def clock(self):
        return self.now

    def empty_search(self, request):
        return {}

    def start_worker(self, store):
        task = asyncio.create_task(store.work())

        async def shutdown():
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        # После каждого теста останавливаем фоновую корутину, даже если проверка упала.
        self.addAsyncCleanup(shutdown)

    def test_bad_values_and_unknown_fields(self):
        # Особый случай — True. В Python bool наследуется от int, но количество
        # результатов должно быть задано именно целым числом.
        for args in [dict(query=" "), dict(query="x\nx"), dict(query="x"*513),
                     dict(query="q", method="sql"), dict(query="q", top_k=True),
                     dict(query="q", top_k=0), dict(query="q", top_k=11),
                     dict(query="q", top_k="1"), dict(query="q", request_id="../file"),
                     dict(query="q", owner="alice")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Search(**args)

    def test_full_queue_allows_retry_but_not_conflict(self):
        # Без воркера первая задача займёт единственное место. Повтору место
        # не нужно, конфликт должен отличаться от перегрузки новой заявкой.
        jobs = Jobs(self.empty_search, capacity=1)
        first = jobs.submit(self.request)
        self.assertEqual(jobs.submit(self.request), first)
        with self.assertRaisesRegex(JobError, "request_conflict"):
            jobs.submit(Search(query="other", request_id="first"))
        with self.assertRaisesRegex(JobError, "busy"):
            jobs.submit(Search(query="other"))
        self.assertEqual(jobs.queue.qsize(), 1)

    async def test_cancel_before_start(self):
        # Подставляем append вместо модели. Пустой список после обработки означает,
        # что отменённое задание даже не дошло до вычисления.
        calls = []
        jobs = Jobs(calls.append)
        job_id = jobs.submit(self.request)["job_id"]
        jobs.cancel(job_id)
        self.start_worker(jobs)
        await asyncio.wait_for(jobs.queue.join(), 2)
        self.assertEqual(calls, [])
        self.assertEqual(jobs.cancel(job_id)["status"], "cancelled")

    async def test_cancel_and_deadline_ignore_late_result(self):
        for cancel in (True, False):
            with self.subTest(cancel=cancel):
                # Управляем порядком событий явно. Поток сигнализирует о старте и ждёт,
                # пока тест отменит задачу или сдвинет время за крайний срок.
                started, release = asyncio.Event(), threading.Event()
                loop = asyncio.get_running_loop()

                def blocked(request):
                    # started принадлежит циклу asyncio. Из другого потока просим сам цикл
                    # выставить событие, затем блокируем только рабочий поток.
                    loop.call_soon_threadsafe(started.set)
                    release.wait(timeout=3)
                    return {"late": True}

                jobs = Jobs(blocked, clock=self.clock, timeout=1)
                self.start_worker(jobs)
                job_id = jobs.submit(self.request)["job_id"]
                try:
                    await asyncio.wait_for(started.wait(), 2)
                    self.assertEqual(jobs.get(job_id).status, "running")
                    if cancel:
                        jobs.cancel(job_id)
                    else:
                        self.now += 2
                        self.assertEqual(jobs.get(job_id).error, "timeout")
                finally:
                    # Всегда отпускаем поток. Он вернёт результат уже после завершения задачи,
                    # и этот поздний ответ не должен изменить статус или заполнить results.
                    release.set()
                await asyncio.wait_for(jobs.queue.join(), 2)
                if cancel:
                    self.assertEqual(jobs.get(job_id).status, "cancelled")
                else:
                    self.assertEqual(jobs.get(job_id).status, "failed")
                self.assertIsNone(jobs.get(job_id).results)

    async def test_retention_and_reuse_after_ttl(self):
        # Готовая запись занимает единственное место до истечения ttl. После очистки
        # тот же request_id должен создать новую задачу с другим номером.
        jobs = Jobs(self.empty_search, clock=self.clock, ttl=10, max_records=1)
        self.start_worker(jobs)
        first = jobs.submit(self.request)["job_id"]
        await asyncio.wait_for(jobs.queue.join(), 2)
        self.assertEqual(jobs.cancel(first)["status"], "done")
        with self.assertRaisesRegex(JobError, "busy"):
            jobs.submit(Search(query="other"))
        self.now += 10
        with self.assertRaisesRegex(JobError, "not_found"):
            jobs.get(first)
        self.assertNotEqual(first, jobs.submit(self.request)["job_id"])

    async def test_backend_errors_and_logs_hide_input(self):
        # Специально помечаем путь, вопрос и ключ словом private. Проверяем,
        # что ни в ответе, ни в журнале нет этих данных, а trace_id для диагностики есть.
        def fail(request):
            raise RuntimeError("private/secret/model.onnx")

        jobs = Jobs(fail)
        self.start_worker(jobs)
        with self.assertLogs("search.jobs", level="INFO") as logs:
            ticket = jobs.submit(Search(query="private question", request_id="private-id"))
            await asyncio.wait_for(jobs.queue.join(), 2)
        response = jobs.get(ticket["job_id"]).response(True)
        self.assertEqual(response["error"], "search_failed")
        self.assertNotIn("private", str(response) + str(logs.output))
        self.assertIn(ticket["trace_id"], str(logs.output))


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def check_error(self, client, code, name, **args):
        result = await client.call_tool(name, args)
        self.assertTrue(result.isError)
        self.assertEqual(result.content[0].text, code)

    async def test_protocol_and_isolation(self):
        # Здесь настоящие MCP-подключения. Каждый connect() запускает свой процесс
        # с отдельной очередью. Передаём Бобу точный номер задачи Алисы и проверяем изоляцию.
        async with connect() as alice, connect() as bob:
            available = await alice.list_tools()
            tools = {}
            for tool in available.tools:
                tools[tool.name] = tool
            self.assertEqual(set(tools), {"start_search", "get_job_status",
                                          "get_search_result", "cancel_search"})
            self.assertFalse(tools["start_search"].inputSchema["additionalProperties"])
            for kw in [dict(path="C:/private"), dict(owner="bob"), dict(top_k="2"),
                       dict(method="invalid"), dict(top_k=11)]:
                await self.check_error(alice, "invalid_arguments", "start_search", query="x", **kw)
            await self.check_error(alice, "invalid_arguments", "get_job_status", job_id="bad")
            args = dict(query=EXAMPLE, top_k=2, method="structure", request_id="retry")
            # Две отправки с одинаковым ключом почти одновременно должны дать один job_id.
            first, retry = await asyncio.gather(call(alice, "start_search", **args),
                                                call(alice, "start_search", **args))
            self.assertEqual(first["job_id"], retry["job_id"])
            ticket = {"job_id": first["job_id"]}
            await self.check_error(alice, "request_conflict", "start_search",
                                   query="other", request_id="retry")
            for tool in ("get_job_status", "get_search_result", "cancel_search"):
                await self.check_error(bob, "not_found", tool, **ticket)
            response = await wait_result(alice, **ticket)
            self.assertEqual(response["status"], "done")
            self.assertEqual(list(response["results"]), ["structure"])
            hits = response["results"]["structure"]
            self.assertEqual(len(hits), 2)
            self.assertEqual(hits[0]["section_id"], "6.1.1")
            self.assertEqual(hits[1]["section_id"], "6.1")
            self.assertEqual(hits[0]["rank"], 1)
            self.assertTrue(hits[0]["url"].startswith("https://docs.python.org/"))
            self.assertEqual(await call(alice, "get_search_result", **ticket), response)
            # В другом процессе тот же request_id свободен. Заодно проверяем на L04,
            # что baseline и structure возвращают первые два раздела в разном порядке.
            await self.check_error(bob, "not_found", "get_search_result", **ticket)
            baseline = await call(bob, "start_search", query=EXAMPLE, method="baseline",
                                  top_k=2, request_id="retry")
            self.assertNotEqual(baseline["job_id"], first["job_id"])
            other = await wait_result(bob, baseline["job_id"])
            self.assertEqual(list(other["results"]), ["baseline"])
            hits = other["results"]["baseline"]
            self.assertEqual(len(hits), 2)
            self.assertEqual(hits[0]["section_id"], "6.1")
            self.assertEqual(hits[1]["section_id"], "6.1.1")
            # 300 точек проходят ограничение по символам, но дают больше 254 токенов.
            # Вызов start_search успешен, а ошибка появляется в результате задачи.
            long_job = await call(alice, "start_search", query="."*300)
            failed = await wait_result(alice, long_job["job_id"])
            self.assertEqual(failed["error"], "query_too_long")


if __name__ == "__main__":
    unittest.main()
