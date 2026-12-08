from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage, AIMessage

from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END

import os
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')


llm_model = init_chat_model(
    "openai:gpt-6-luna",
    api_key=OPENAI_API_KEY
)


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


graph_builder = StateGraph(State)   

def generate(state: State) -> State:
    messages = state["messages"]
    response = llm_model.invoke(messages)
    
    return {"messages": [response]}

graph_builder.add_node("generate", generate)

graph_builder.add_edge(START, "generate")
graph_builder.add_edge("generate", END)

graph = graph_builder.compile()

#------------ 여기서부터 달라진 코드가 있음
from langchain.messages import HumanMessage

while True:
    user_input = input("User: ")
    if user_input.lower() in ["exit", "quit", "q"]:
        break

    for event in graph.stream(
        {"messages": [HumanMessage(user_input)]}, 
        stream_mode="values"
    ):
        event["messages"][-1].pretty_print()

    print(f'\n현재 메시지 개수: {len(event["messages"])}\n-------------------\n')