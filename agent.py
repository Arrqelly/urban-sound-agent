"""LLM выбирает инструменты, а граф ограничивает число обращений к ним."""

import json
import os
from typing import Annotated

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode


MAX_TOOL_ROUNDS = 3

SYSTEM = """Ты помогаешь разбирать загруженную аудиозапись.
CNN знает только классы из переданного списка. Для точного короткого участка
выбери classify_clip. Для поиска события по всей записи выбери scan_recording.
Если результаты неоднозначны, можно проверить соседнее окно через classify_clip.
После получения результатов ответь по-русски и кратко. Бери классы и таймкоды
только из результатов инструментов. Помечай needs_review как требующий ручной
проверки. Значения score выводятся отдельно, не пересказывай их в ответе.
Пустой label означает, что фрагмент не был классифицирован. Если в доступных
результатах событие не найдено, так и скажи. Не отвечай о звуке без измерений."""


def create_chat_model():
    from langchain_gigachat import GigaChat

    return GigaChat(
        model=os.getenv("GIGACHAT_MODEL", "GigaChat-2"),
        temperature=0.1, timeout=30, verify_ssl_certs=True,
    )


class AudioState(MessagesState):
    tool_rounds: int


def build_agent(model, analyzer):
    @tool
    def classify_clip(
        start_seconds: Annotated[float, "Начало фрагмента в секундах"] = 0.0,
        duration_seconds: Annotated[float, "Длительность от 0 до 4 секунд, не включая 0"] = 4.0,
    ) -> dict:
        """Распознать один короткий участок текущей аудиозаписи."""
        return {"windows": [analyzer.classify_clip(start_seconds, duration_seconds)]}

    @tool
    def scan_recording() -> dict:
        """Разобрать всю текущую запись по четырёхсекундным окнам."""
        return {"windows": analyzer.scan_recording()}

    tools = [classify_clip, scan_recording]
    bound_model = model.bind_tools(tools, tool_choice="auto")
    tool_node = ToolNode(tools, handle_tool_errors=True)

    def ask_model(state):
        active_model = bound_model if state["tool_rounds"] < MAX_TOOL_ROUNDS else model
        return {"messages": [active_model.invoke(state["messages"])]}

    def run_tools(state):
        return {**tool_node.invoke({"messages": state["messages"]}),
                "tool_rounds": state["tool_rounds"] + 1}

    def next_step(state):
        last = state["messages"][-1]
        if getattr(last, "tool_calls", []) and state["tool_rounds"] < MAX_TOOL_ROUNDS:
            return "tools"
        return END

    graph = StateGraph(AudioState)
    graph.add_node("agent", ask_model)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", next_step, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def analyze_request(model, analyzer, question):
    graph = build_agent(model, analyzer)
    classes = ", ".join(analyzer.settings["class_names"])
    system = f"{SYSTEM}\nКлассы CNN: {classes}. Длительность записи: {analyzer.duration:.3f} с."
    result = graph.invoke(
        {"messages": [SystemMessage(content=system), HumanMessage(content=question)], "tool_rounds": 0},
        config={"max_concurrency": 1},
    )
    steps = []
    observations = []
    for message in result["messages"]:
        if not isinstance(message, ToolMessage):
            continue
        steps.append((message.name, message.status))
        if message.status == "success":
            observations.extend(json.loads(message.content)["windows"])
    if not observations:
        trace = ", ".join(f"{name} ({status})" for name, status in steps)
        detail = f" Вызовы: {trace}." if trace else ""
        raise RuntimeError("Агент не получил результатов распознавания." + detail)

    answer = result["messages"][-1].content
    if isinstance(answer, list):
        answer = "\n".join(block if isinstance(block, str) else block.get("text", "") for block in answer)
    return answer.strip(), steps, observations
