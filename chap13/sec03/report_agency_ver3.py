# %%  
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage, AIMessage
import os
from dotenv import load_dotenv

load_dotenv()
openai_api_key = os.environ.get("OPENAI_API_KEY")

llm_model = init_chat_model(
    "openai:gpt-6-luna",
    api_key=openai_api_key
)

# %%
from pydantic import BaseModel, Field

class Chapter(BaseModel):
    title: str = Field(..., description="장 제목")
    sections: list[str] = Field(..., description="장의 세부 항목 목록")
    core_message: str = Field(..., description="장 핵심 내용")

class Outline(BaseModel):
    title: str = Field(..., description="보고서 목차 제목")
    main_message: str = Field(..., description="보고서의 핵심 메시지")
    chapters: list[Chapter] = Field(..., description="보고서 목차의 장 목록")
    
class Reference(BaseModel):
    title: str = Field(..., description="참고자료 제목")
    url: str = Field(..., description="참고자료 URL")
    searched_at: str = Field(..., description="검색 시각 (YYYY-MM-DD HH:MM:SS 형식)")

class Report(BaseModel):
    title: str = Field(..., description="보고서 제목")
    content: str = Field(..., description="보고서 내용")
    references: list[Reference] = Field(..., description="참고자료 목록")

# %% 

from typing import TypedDict

class State(TypedDict):
    client_requirements: str = ""
    outline: Outline = Outline(title="", main_message="", chapters=[])  
    final_report: Report = Report(
        title="", 
        content="", 
        references=[]
    )
# %%
from typing import Literal, Union
from tavily import TavilyClient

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
    
    response = tavily_client.search(
        query,
        time_range=time_range,
        include_answer=include_answer
    )
    return response

# %%
from langchain.agents import create_agent

def make_outline(state: State) -> State:
    client_requirements = state["client_requirements"]

    agent = create_agent(
        llm_model,
        system_prompt=(
            "너는 문화산업 분야에 대한 전문적인 보고서를 작성하는 컨설팅펌의 연구원이다. "
            "클라이언트의 요구사항을 바탕으로 전문적인 보고서를 작성하기 위한 목차를 작성해라."
        ),
        tools=[tavily_search, get_current_time],
        response_format=Outline
    )

    response = agent.invoke({
        "messages": [HumanMessage(content=f"클라이언트 요구사항: {client_requirements}\n보고서 목차를 작성해 주세요.")]
    })

    for message in response["messages"]:
        message.pretty_print()

    outline = response["structured_response"]

    return {"outline": outline}

def generate(state: State) -> State:
    client_requirements = state["client_requirements"]
    outline = state["outline"]
    
    agent = create_agent(
        llm_model,
        system_prompt=(
            "너는 문화산업 분야에 대한 전문적인 보고서를 작성하는 컨설팅펌의 연구원이다. \n"
            "클라이언트의 요구사항을 바탕으로, 미리 작성된 목차에 맞는 전문적인 보고서를 작성해라.\n"
            f"보고서 목차: {outline}\n"
            "목차의 내용을 바탕으로 각 챕터별로 최소 100자 이상의 충분한 메시지가 담기도록 디테일한 보고서를 작성해라. 보고서 작성을 위해 적극적으로 인터넷을 활용하라.\n"
            "신뢰할만한 정보를 인터넷에서 수집하고 보고서 작성에 활용하고, 출처표시를 반드시 해라."
        ),
        tools=[tavily_search, get_current_time],
        response_format=Report
    )

    response = agent.invoke({
        "messages": [HumanMessage(content=client_requirements)]
    })

    for message in response["messages"]:
        message.pretty_print()

    report = response["structured_response"]

    return {"final_report": report}

# %%

from langgraph.graph import StateGraph, START, END

graph_builder = StateGraph(State)

graph_builder.add_node("make_outline", make_outline)
graph_builder.add_node("generate", generate)

graph_builder.add_edge(START, "make_outline")
graph_builder.add_edge("make_outline", "generate")
graph_builder.add_edge("generate", END)

graph = graph_builder.compile()

from IPython.display import Image, display
try:
    display(Image(graph.get_graph().draw_mermaid_png()))
except Exception: 
    pass

# %%

response = graph.invoke({
    "client_requirements": "JYP 엔터테인먼트와 하이브 엔터테인먼트를 비교하고, 향후 5년간의 전망을 분석하는 보고서를 작성해 주세요."
})

print(type(response))

for key, value in response.items():
    print(f"{key}: {value}")
# %%
from datetime import datetime

title = response["final_report"].title
content = response["final_report"].content
references = response["final_report"].references

now = datetime.now().strftime("%Y_%m%d_%H%M%S")

from pathlib import Path

report_dir = Path("chap13/sec03/reports")
report_dir.mkdir(parents=True, exist_ok=True)
with (report_dir / f"outline_{now}.md").open("w", encoding="utf-8") as f:
    f.write(f"# {response['outline'].title}\n\n")
    f.write(f"## 핵심 메시지\n{response['outline'].main_message}\n\n")
    f.write("## 목차\n")
    for chapter in response['outline'].chapters:
        f.write(f"### {chapter.title}\n")
        f.write(f"- 핵심 내용: {chapter.core_message}\n")
        for section in chapter.sections:
            f.write(f"  - {section}\n")
        f.write("\n")

with (report_dir / f"report_{now}.md").open("w", encoding="utf-8") as f:
    f.write(f"# {title}\n\n")
    f.write(content)
    if references:
        f.write("\n\n## References\n")
        for ref in references:
            f.write(f"- [{ref.title}]({ref.url}) (Searched at: {ref.searched_at})\n")
# %%
