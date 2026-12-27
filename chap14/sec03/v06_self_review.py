from langchain.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict, NotRequired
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

from pydantic import BaseModel, Field


class Chapter(BaseModel):
    title: str = Field(description="장 제목")
    sections: list[str] = Field(description="장의 세부 항목 목록")
    core_message: str = Field(description="이 장에서 전달해야 할 핵심 내용")


class Outline(BaseModel):
    title: str = Field(description="보고서 제목")
    main_message: str = Field(description="보고서 전체의 핵심 메시지")
    chapters: list[Chapter] = Field(description="보고서의 장 구성")


class Reference(BaseModel):
    title: str = Field(description="참고자료 제목")
    url: str = Field(description="참고자료 URL")
    searched_at: str = Field(description="검색 시각 (YYYY-MM-DD HH:MM:SS 형식)")


class Report(BaseModel):
    title: str = Field(description="보고서 제목")
    content: str = Field(description="완성된 보고서 본문")
    references: list[Reference] = Field(description="참고자료 목록")


class Review(BaseModel):
    is_complete: bool = Field(description="보고서가 충분히 완성도가 높은지 여부")
    goto: Literal[
        "communicator", "make_outline", "generate_report"
    ] = Field(description=(
        "다음에 수행할 작업을 판단한다. "
        "make_outline: 보고서 목차를 수정하거나 새로 작성해야 하는 경우, \n"
        "generate_report: 보고서를 작성하거나 수정해야 하는 경우, \n"
        "communicator: 보고서가 충분히 완성되어 외부와 소통할 준비가 된 경우"
    ))
    feedback: str = Field(description="보고서 완성도가 부족한 경우, 보고서에 대한 피드백 및 개선 제안한다. 완성도가 높다면 '보고서가 충분히 완성도가 높습니다.'라고 작성한다.")


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    outline: NotRequired[dict | None]
    final_report: NotRequired[dict | None]
    review: NotRequired[dict | None]

# ============================================================
# 도구 설정
# ============================================================
from tavily import TavilyClient
from typing import Union, Literal

def get_current_time() -> str:
    """
    현재 시간을 문자열로 반환하는 함수입니다.

    Returns:
        str: 현재 시간 (YYYY-MM-DD HH:MM:SS 형식)
    """
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def tavily_search(
    query: str,
    time_range: Literal["day", "week", "month", "year"] = "day",
    include_answer: Union[bool, Literal["basic", "advanced"]] = False
) -> dict:
    """
    Tavily 검색을 수행하는 함수입니다. 인터넷 검색을 통해 최신 정보를 가져옵니다.

    Args:
        query (str): 검색 쿼리 문자열
        time_range (Literal["day", "week", "month", "year"]): 검색 기간
        include_answer (Union[False, Literal["basic", "advanced"]]): 답변 포함 여부

    Returns:
        dict: Tavily 검색 결과
    """
    tavily_client = TavilyClient()

    print(f"Tavily 검색 수행: query='{query}', time_range='{time_range}', include_answer='{include_answer}'")
    
    response = tavily_client.search(
        query,
        time_range=time_range,
        include_answer=include_answer
    )

    # print(response)
    
    return response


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
    outline = state.get("outline", None)
    report = state.get("final_report", None)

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


# ============================================================
# 목차 작성 에이전트
# ============================================================
from langchain.agents import create_agent
from datetime import datetime

now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
os.makedirs("./chap14/reports", exist_ok=True)

def make_outline(state: State) -> Command[Literal["communicator", "generate_report"]]:
    current_outline = state.get("outline")
    review = state.get("review")

    if current_outline is None:
        current_outline_info = "기존 목차는 없다."
    else:
        current_outline_info = (
            "기존 목차가 있다. 사용자가 수정을 요청했다면 이를 반영해야 한다.\n"
            f"{current_outline}"
        )

    if review and review.get("is_complete") is False:
        current_outline_info += (
            "자체 검토 결과 보고서 완성도가 낮아, 목차 수정을 요청했다. "
            "피드백을 반영하여 목차를 수정해야 한다."
            "====== Feedback ======\n"
            f"{review.get('feedback')}\n"
        )

    system_prompt = (
        "너는 문화산업 분야의 전문 컨설턴트이다.\n"
        "사용자의 요구사항을 바탕으로 전문적인 보고서 목차를 작성해야 한다.\n\n"

        "목차에는 다음 정보가 포함되어야 한다.\n"
        "- 보고서 제목\n"
        "- 보고서 전체의 핵심 메시지\n"
        "- 각 장의 제목\n"
        "- 각 장의 세부 항목\n"
        "- 각 장에서 전달할 핵심 내용\n\n"

        "목차는 논리적인 흐름을 가져야 하며, 최신자료에 기반하여 작성되어야 한다. \n"
        "필요한 경우, 인터넷 검색을 통해 신뢰할만한 정보를 수집하고, 활용해야 한다. \n"
        "사용자의 보고서 목적과 요구사항을 충실히 반영해야 한다.\n\n"

        f"{current_outline_info}"
    )

    agent = create_agent(
        llm_model,
        system_prompt=system_prompt,
        tools=[tavily_search, get_current_time],
        response_format=Outline
    )

    response = agent.invoke({
        "messages": state.get("messages", [])
    })

    outline = response["structured_response"]


    with open(f"./chap14/reports/{now_str}_outline.md", "w", encoding="utf-8") as f:
        f.write(f"# {outline.title}\n\n")
        f.write(f"## 핵심 메시지\n{outline.main_message}\n\n")
        for idx, chapter in enumerate(outline.chapters, start=1):
            f.write(f"## 장 {idx}: {chapter.title}\n")
            f.write(f"### 세부 항목\n")
            for item in chapter.sections:
                f.write(f"- {item}\n")
            f.write(f"### 핵심 내용\n{chapter.core_message}\n\n")


    response_message = AIMessage(
        content=(
            "다음과 같이 보고서 목차를 구성했습니다.\n\n"
            f"{outline}\n\n"
            "이 목차대로 보고서를 작성해도 될까요? "
            "수정할 부분이 있다면 말씀해 주세요."
        )
    )
    
    if review and review["goto"] == "make_outline":
        return Command(
            goto="generate_report",
            update={
                "outline": outline.model_dump(),
                "messages": [response_message],
            }   
        )
    else:
        return Command(
            goto="communicator",
            update={
                "outline": outline.model_dump(),
                "messages": [response_message],
            }
        )


def generate_report(state: State) -> State:
    print("\ngenerate_report called------------------------------------")
    outline = state["outline"]

    review = state.get("review")

    if review and review.get("is_complete") is False:
        previous_report = state.get("final_report")

        feedback_info = (
            "지난 번 보고서 버전을 자체 검토했으나, 완성도가 낮아 수정을 요청했다. "

            "===== Previous Report =====\n"
            f"{previous_report}\n"
            "------------------------------\n"

            "피드백을 반영하여 보고서를 작성해야 한다.\n"
            "====== Feedback ======\n"
            f"{review.get('feedback')}\n"
        )
    else:
        feedback_info = ""
    
    agent = create_agent(
        llm_model,
        system_prompt=(
            "너는 문화산업 분야에 대한 전문적인 보고서를 작성하는 컨설팅펌의 연구원이다. \n"
            "클라이언트의 요구사항을 바탕으로, 미리 작성된 목차에 맞는 전문적인 보고서를 작성해라.\n"
            f"보고서 목차: {outline}\n"
            "목차의 내용을 바탕으로 각 챕터별로 최소 100자 이상의 충분한 메시지가 담기도록 디테일한 보고서를 작성해라. 보고서 작성을 위해 적극적으로 인터넷을 활용하라.\n"

            f"{feedback_info}\n"

            "신뢰할만한 정보를 인터넷에서 수집하고 보고서 작성에 활용하고, 출처표시를 반드시 해라."
        ),
        tools=[tavily_search, get_current_time],
        response_format=Report
    )

    response = agent.invoke({
        "messages": state.get("messages", [])
    })

    report = response["structured_response"]

    response_message = AIMessage(
        content=f'{report} \n\n위와 같이 보고서가 작성되었습니다.'
    )

    
    with open(f"./chap14/reports/{now_str}_report.md", "w", encoding="utf-8") as f:
        f.write(f"# {report.title}\n\n")    
        f.write(f"{report.content}")

        if report.references:
            f.write("\n\n## References\n")
            for ref in report.references:
                f.write(f"- [{ref.title}]({ref.url}) (Searched at: {ref.searched_at})\n")

    return {
        "final_report": report.model_dump(),
        "messages": [response_message],
    }

def review_report(state: State) -> Command[Literal["communicator", "make_outline", "generate_report"]]:
    print("\nreview_report called------------------------------------")
    report = state["final_report"]
    
    system_prompt = (
        "너는 문화산업 분야에 대한 전문적인 보고서를 작성하는 컨설팅펌의 연구원이다. \n"
        "현재 작성된 보고서를 읽어보고, 개선이 필요한지, 혹은 충분히 완성도가 높은지 판단하라.\n"
        "\n================보고서 내용=============\n"
        f"{report}\n"
        "========================================\n"

        "근거가 있는 주장인지나 데이터인지, 논리적 비약은 없는지, 완성도가 낮은 챕터가 없는지 등을 검토하고, 보고서의 완성도를 평가하라. \n"

        "보고서가 충분히 완성도가 높다면, 완성했다고 판단하라. \n"
        "보고서가 충분히 완성도가 높지 않다면, 어떤 부분이 부족한지 구체적으로 지적하고, 개선할 수 있는 방법을 제안하라."
    )

    review_agent = create_agent(
        llm_model,
        system_prompt=system_prompt,
        tools=[tavily_search, get_current_time],
        response_format=Review
    )

    response = review_agent.invoke({
        "messages": state.get("messages", [])
    })

    review = response["structured_response"]

    if review.is_complete:
        print("보고서 완성도가 충분히 높음. communicator로 이동.")
        messages = response.get("messages", []) + [AIMessage(content="보고서가 충분히 완성도가 높습니다.")]
        goto = "communicator"
    else:
        print(f"보고서 완성도가 낮음. 피드백: {review.feedback}")
        messages = response.get("messages", []) + [AIMessage(content=review.feedback)]
        goto = review.goto

    return Command(
        goto=goto,
        update={"messages": messages, "review": review.model_dump()}
    )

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
graph_builder.add_node("review_report", review_report)

graph_builder.add_edge(START, "define_next_work")
graph_builder.add_edge("generate_report", "review_report")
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
        "messages": [HumanMessage(content=user_input)],
        "review": None
    }

    for event in graph.stream(
        input_state,
        config=thread_config,
        stream_mode=["messages"],
        subgraphs=True,
        version="v2"
    ):
        if event["type"] == "messages":
            msg, metadata = event["data"]
            print(msg.text, end="", flush=True)

    print("\n--------------------------------\n")