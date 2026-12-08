from langchain.messages import SystemMessage, HumanMessage
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict
from typing import Annotated, Literal
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

import os
from dotenv import load_dotenv

# ============================================================
# 환경 설정
# ============================================================

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY가 설정되어 있지 않습니다.")


llm_model = init_chat_model(
    "openai:gpt-6-luna",
    api_key=OPENAI_API_KEY,
)

# ===========================================================
# 모델 및 상태 정의
# ============================================================

class NextWork(TypedDict):
    work: Literal[
        "communicator",
        "make_outline",
        "generate_report"
    ]

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    outline: str = ""
    final_report: str = ""

# ============================================================
# 노드 설정
# ============================================================
from langgraph.types import Command

def define_next_work(state: State) -> Command[Literal["communicator", "make_outline", "generate_report"]]:
    """
    다음에 수행할 작업을 결정하는 노드입니다.

    Args:
        state (State): 현재 상태

    Returns:
        Literal["communicator", "make_outline", "generate_report"]: 다음에 수행할 작업
    """
    print("define_next_work called ----------")

    messages = state.get("messages", [])
    outline = state.get("outline")
    report = state.get("final_report")

    if outline is None:
            outline_info = "현재 작성된 목차가 없다."
    else:
        outline_info = (
            "현재 작성된 목차가 있다.\n"
            f"{outline}"
        )

    if report is None:
        report_info = "현재 작성된 보고서가 없다."
    else:
        report_info = (
            "\n현재 작성된 보고서가 있다.\n"
            f"{report}"
        )


    system_message = SystemMessage(
        content=(
            "너는 문화산업 분야의 전문 컨설턴트이며 "
            "보고서 작성 workflow의 다음 작업을 결정해야 한다.\n\n"

            "가능한 작업은 다음 세 가지이다.\n\n"

            "communicator:\n"
            "- 사용자의 요구사항이 아직 충분히 명확하지 않은 경우\n"
            "- 보고서의 주제, 목적, 대상, 범위 등에 대한 추가 확인이 필요한 경우\n"
            "- 사용자의 요청이 애매해서 바로 목차나 보고서를 작성하기 어려운 경우\n\n"

            "make_outline:\n"
            "- 보고서 작성에 필요한 요구사항이 충분히 명확한 경우\n"
            "- 아직 목차가 없는 경우\n"
            "- 기존 목차가 있더라도 사용자가 목차 수정을 요청한 경우\n\n"

            "generate_report:\n"
            "- 이미 보고서 목차가 존재하는 경우에만 선택 가능하다.\n"
            "- 사용자가 해당 목차에 동의했거나 보고서 작성을 명시적으로 요청한 경우\n"
            "- 이미 보고서가 있고 사용자가 보고서 본문 수정을 요청한 경우\n\n"

            "중요한 규칙:\n"
            "- 목차가 있다는 이유만으로 generate_report를 선택하면 안 된다.\n"
            "- 사용자가 목차에 동의했거나 보고서 작성을 요청했는지 확인해야 한다.\n"
            "- 사용자가 목차 수정을 요구했다면 make_outline을 선택한다.\n"
            "- 정보가 부족하면 communicator를 선택한다.\n\n"

            "현재 workflow 상태:\n"
            f"\n목차----\n{outline_info}\n"
            f"\n보고서----\n{report_info}"
        )
    )

    llm_next_work = llm_model.with_structured_output(NextWork)

    next_work = llm_next_work.invoke([
        system_message,
        *messages
    ])

    print(f"\nNext work decision: {next_work['work']}\n")

    if next_work["work"] == "generate_report":
        if not outline or len(str(outline).strip()) < 30:
            print("generate_report를 선택했지만, 목차가 충분히 작성되지 않았습니다. make_outline로 이동합니다.")

            return Command(
                goto="make_outline"
            )
            

    return Command(
        goto=next_work["work"]
    )

def make_outline(state: State) -> State:
    # TODO: Implement the logic for making an outline based on the state
    outline = "Sample Outline (make_outline 은 아직 구현되지 않았습니다.)"
    print(f"Generated outline: {outline}")
    
    return {
        "messages": ["아직 목차를 작성하는 로직이 구현되지 않았습니다."],
        "outline": outline
    }

def generate_report(state: State) -> State:
    # TODO: Implement the logic for generating a report based on the state
    report = "Sample Report (generate_report 은 아직 구현되지 않았습니다.)"
    print(f"Generated report: {report}")

    return {
        "messages": ["아직 보고서를 작성하는 로직이 구현되지 않았습니다."],
        "final_report": report
    }

def communicator(state: State) -> State:
    print("communicator called ----------")
    
    system_prompt = (
        "너는 문화산업 분야에 대한 전문적인 보고서를 작성하는 컨설팅펌의 연구원이다. "
        "현재 진행상태(목차, 보고서 원문)은 다음과 같다. \n"
        "------------ 목차 ----------------\n"
        f"{state.get('outline', '아직 작성된 목차가 없다.')}\n"
        "------------ 보고서 원문 ----------------\n"
        f"{state.get('final_report', '아직 작성된 보고서가 없다.')}\n"
        "-----------------------------------\n\n"

        "아직 작업된 내용이 없다면, 앞으로 어떻게 진행하는게 좋을지 사용자에게 질문하고, 요구사항을 파악하라. \n\n"
        "현재까지 작업된 내용이 있다면, 기존 대화 내용과 작업 결과가 만족스러운지 확인하라. \n"

        "다음 원칙을 따른다.\n"
        "1. 보고서의 주제나 목적이 충분히 명확하지 않다면 "
        "필요한 내용을 사용자에게 질문한다.\n"
        "2. 질문은 공손하고 간결하며 구체적으로 한다.\n"
        "3. 이미 사용자가 제공한 정보를 다시 질문하지 않는다.\n"
        "4. 한 번에 지나치게 많은 질문을 하지 않는다.\n"
        "5. 여기서는 보고서 목차를 작성하지 않는다.\n"
        "6. 여기서는 보고서 본문을 작성하지 않는다.\n"
        "7. 기존 목차나 보고서 전문을 반복해서 보여주지 않는다.\n"

        "보고서 본문까지 완성되었다면, 만족하는지 물어봐라."
    )

    system_message = SystemMessage(
        content=system_prompt
    )

    response = llm_model.invoke([
        system_message,
        *state.get("messages", [])  
    ])

    return {"messages": [response]}

# ============================================================
# 그래프 설정
# ============================================================

graph_builder = StateGraph(State)
graph_builder.add_node("define_next_work", define_next_work)
graph_builder.add_node("make_outline", make_outline)
graph_builder.add_node("generate_report", generate_report)
graph_builder.add_node("communicator", communicator)

graph_builder.add_edge(START, "define_next_work")
graph_builder.add_edge("make_outline", "communicator")
graph_builder.add_edge("generate_report", "communicator")
graph_builder.add_edge("communicator", END)

graph = graph_builder.compile(
    checkpointer=InMemorySaver()
)

absolute_path = os.path.abspath(__file__)
try:
    graph.get_graph().draw_mermaid_png(
        output_file_path=absolute_path.replace('.py', '.png')
    )
except ValueError as exc:
    print(f'그래프 이미지를 저장하지 못했습니다: {exc}')

thread_config = {
    "configurable": {
        "thread_id": "some_unique_thread_id"
    }
}

# ============================================================
# CLI 설정
# ============================================================
while True:
    user_input = input("User: ")
    
    if user_input.lower() in ["exit", "quit"]:
        print("프로그램을 종료합니다.")
        break

    input_state = {
        "messages": [HumanMessage(content=user_input)]
    }

    for event in graph.stream(
        input_state,
        config=thread_config,
        stream_mode=["messages"],
        version="v2"
    ):
        if event["type"] == "messages":
            msg, metadata = event["data"]
            print(msg.text, end="", flush=True)

    print("\n--------------------------------\n")