"""Клиент запускает сервер, отправляет вопрос и показывает результат."""
import argparse
import asyncio
import secrets
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Начать чтение ДЗ 2 удобно с demo(). Этот клиент вызывает поиск через MCP.
# Вопрос L04 из ДЗ 1 позволяет сравнить первые места обоих методов на одном примере.
ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = "How can I run a module's command line interface only when it is executed as a script?"


@asynccontextmanager
async def connect():
    # Запускаем сервер тем же Python, что и клиент. Так оба процесса видят
    # пакеты одного виртуального окружения. Обмен идёт через stdin и stdout.
    params = StdioServerParameters(command=sys.executable, args=["-m", "HW2.server"], cwd=ROOT)
    async with stdio_client(params) as streams:
        async with ClientSession(*streams) as client:
            # Сначала стороны согласуют возможности MCP. yield отдаёт готовый клиент
            # в блок async with connect(). При выходе из блока закрываются сессия и потоки.
            await client.initialize()
            yield client


async def call(client, name, **kwargs):
    # kwargs собирает именованные аргументы в словарь для вызова инструмента.
    # isError означает ошибку самого вызова, например неверный формат job_id.
    # Ошибка уже принятого поиска придёт позже как статус failed внутри данных.
    response = await client.call_tool(name, kwargs)
    if response.isError:
        raise RuntimeError(response.content[0].text)
    return response.structuredContent


async def wait_result(client, job_id, progress=False):
    previous = "pending"
    # Ограничиваем общее ожидание. У сервера на задачу 300 секунд,
    # у клиента есть ещё 15 секунд на опрос и получение ответа.
    async with asyncio.timeout(315):
        while True:
            state = await call(client, "get_job_status", job_id=job_id)
            # Печатаем только изменения. Быстрый поиск может перейти из pending в done
            # между двумя опросами, тогда клиент не успеет увидеть running.
            status = state["status"]
            if progress and status != previous:
                print("get_job_status  ->", status, flush=True)
            previous = status
            # При любом конечном статусе запрашиваем итог. Если ждать только done,
            # после отмены или ошибки цикл бесполезно работал бы до таймаута.
            if status in {"done", "cancelled", "failed"}:
                return await call(client, "get_search_result", job_id=job_id)
            # Проверяем статус пять раз в секунду. Во время паузы клиент
            # может обслуживать другие задачи.
            await asyncio.sleep(0.2)


async def demo(args):
    async with connect() as client:
        # Сначала спрашиваем у сервера, какие инструменты он предоставляет.
        tools = await client.list_tools()
        names = []
        for tool in tools.tools:
            names.append(tool.name)
        print("tools/list      ->", ", ".join(names))

        # Клиент придумывает request_id для этой отправки. При повторе того же
        # запроса в живой сессии нужно передать тот же ключ. Демо отправляет его один раз.
        ticket = await call(
            client,
            "start_search",
            query=args.query,
            method=args.method,
            top_k=args.top_k,
            request_id=secrets.token_hex(8),
        )

        # В ответ на start_search приходит талон. По выданному сервером job_id
        # можно проверять статус, забрать результат или отменить поиск.
        print("start_search    ->", ticket["status"], ticket["job_id"], flush=True)
        job_id = ticket["job_id"]
        result = await wait_result(client, job_id, progress=True)
        if result["status"] != "done":
            raise RuntimeError(result.get("error", result["status"]))

        print("get_search_result")
        for method, hits in result["results"].items():
            print(f"\n{method}")
            for hit in hits:
                print(f"  {hit['rank']}. {hit['section_id']:<10} {hit['title']}")
            # У каждого результата есть URL. В терминале показываем ссылку только на первое место.
            print("  ", hits[0]["url"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default=EXAMPLE)
    parser.add_argument("--method", choices=["baseline", "structure", "both"], default="both")
    # Для наглядности просим три раздела. Если вообще не передать top_k
    # инструменту, модель Search на сервере выберет пять.
    parser.add_argument("--top-k", type=int, default=3)
    try:
        asyncio.run(demo(parser.parse_args()))
    except (RuntimeError, TimeoutError, ExceptionGroup) as exc:
        while isinstance(exc, ExceptionGroup):
            exc = exc.exceptions[0]
        sys.exit(f"MCP demo failed: {exc}")
