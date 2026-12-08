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
from typing import TypedDict

class State(TypedDict):
    client_requirements: str = ""
    final_report: str = ""


# %%
from langchain.agents import create_agent

def generate(state: State) -> State:
    client_requirements = state["client_requirements"]

    agent = create_agent(
        llm_model,
        system_prompt=(
            "너는 문화산업 분야에 대한 전문적인 보고서를 작성하는 컨설팅펌의 연구원이다. "
            "클라이언트의 요구사항을 바탕으로 전문적인 보고서를 작성해라."
        )
    )

    response = agent.invoke({
        "messages": [HumanMessage(content=client_requirements)]
    })

    for message in response["messages"]:
        message.pretty_print()
    
    return {"final_report": response["messages"][-1].content}

# %% 

from langgraph.graph import StateGraph, START, END

graph_builder = StateGraph(State)

graph_builder.add_node("generate", generate)

graph_builder.add_edge(START, "generate")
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
