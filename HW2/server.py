"""MCP-сервер. Клиент запускает этот файл отдельным процессом."""

import asyncio
import logging

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from pydantic import ValidationError

from HW2.backend import PythonTutorial
from HW2.jobs import JobError, Jobs, Search, Ticket

# У каждого процесса свои очередь и задачи. Соседний клиент их не видит.
tutorial = PythonTutorial()
jobs = Jobs(tutorial.search)
server = Server("python-tutorial-search", version="1.0.0")

# Для запуска нужны параметры поиска. Для остальных действий достаточно номера задачи.
TOOLS = {
    "start_search": (Search, "Queue an English Python Tutorial question. Returns a job_id. "
                     "Use the same request_id only when retrying the same request."),
    "get_job_status": (Ticket, "Check pending, running, done, failed or cancelled in this session."),
    "get_search_result": (Ticket, "Read ranked sections if done, otherwise return current status."),
    "cancel_search": (Ticket, "Cancel pending or running work. Terminal states stay unchanged."),
}


@server.list_tools()
async def list_tools():
    # Клиент спрашивает, какие действия доступны и какие поля надо передать.
    tools = []
    for name in TOOLS:
        model, description = TOOLS[name]
        schema = model.model_json_schema()
        tool = types.Tool(name=name, description=description, inputSchema=schema)
        tools.append(tool)
    return tools


def error(code):
    message = types.TextContent(type="text", text=code)
    return types.CallToolResult(isError=True, content=[message])


# Проверяем поля сами через model_validate, чтобы при ошибке вернуть короткий
# код без исходного вопроса и других данных клиента.
@server.call_tool(validate_input=False)
async def call_tool(name, arguments):
    if name not in TOOLS:
        return error("unknown_tool")

    try:
        if name == "start_search":
            request = Search.model_validate(arguments)
            return jobs.submit(request)

        ticket = Ticket.model_validate(arguments)
        if name == "cancel_search":
            return jobs.cancel(ticket.job_id)

        # При обычном опросе статуса список разделов пересылать не нужно.
        job = jobs.get(ticket.job_id)
        if name == "get_search_result":
            return job.response(include_result=True)
        return job.response()

    except ValidationError:
        return error("invalid_arguments")
    except JobError as problem:
        return error(str(problem))
    except Exception:
        return error("internal_error")


async def main():
    # Сервер принимает команды через стандартный ввод и пишет ответы в stdout.
    # Параллельно фоновая корутина забирает задачи из очереди.
    async with stdio_server() as (reader, writer):
        worker = asyncio.create_task(jobs.work())
        try:
            options = server.create_initialization_options()
            await server.run(reader, writer, options)
        finally:
            # Клиент отключился. Останавливаем обработчик, даже если очередь пуста.
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass


if __name__ == "__main__":
    # Стандартный logging пишет в stderr, чтобы не мешать сообщениям MCP.
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("search.jobs").setLevel(logging.INFO)
    asyncio.run(main())
