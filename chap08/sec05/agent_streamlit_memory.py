from datetime import datetime
import uuid

import pytz
import streamlit as st
import yfinance as yf
from dotenv import load_dotenv
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()


def get_current_time(timezone: str) -> str:
    """
    주어진 시간대의 현재 시간을 문자열로 반환합니다.

    Args:
        timezone (str): 시간대 문자열 (예: "Asia/Seoul")

    Returns:
        str: 현재 시간과 시간대 문자열
    """
    tz = pytz.timezone(timezone)
    now = datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
    now_timezone = f"{now} {timezone}"
    print(now_timezone)
    return now_timezone


def get_yf_stock_recommendations(ticker: str):
    """
    주어진 주식 티커에 대한 추천 정보를 마크다운 형식으로 반환합니다.

    Args:
        ticker (str): 주식 티커 (예: "AAPL")

    Returns:
        str: 추천 정보를 마크다운 형식으로 변환한 문자열
    """
    stock = yf.Ticker(ticker)
    recommendations = stock.recommendations
    recommendations_md = recommendations.to_markdown()  # 데이터프레임을 마크다운 형식으로 변환
    print(recommendations_md)
    return recommendations_md


st.title("AI Agent with Streamlit")


def create_my_agent():
    return create_agent(
        model="openai:gpt-6-luna",
        system_prompt="너는 친절한 도우미다. 존댓말로 공손히 답하라.",
        tools=[get_current_time, get_yf_stock_recommendations],
        checkpointer=InMemorySaver(),
    )


# Streamlit이 스크립트를 다시 실행해도 에이전트와 대화 상태를 유지합니다.
if "agent" not in st.session_state:
    st.session_state.agent = create_my_agent()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("메시지를 입력하세요")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    thread_config = {"configurable": {"thread_id": st.session_state.thread_id}}

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        full_answer = ""
        tool_logs = []
        tool_placeholder = None
        stream = st.session_state.agent.stream_events(
            {"messages": [{"role": "user", "content": user_input}]},
            thread_config,
            version="v3",
        )
        for kind, item in stream.interleave("messages", "tool_calls"):
            if kind == "messages":
                for token in item.text:
                    full_answer += token
                    answer_placeholder.markdown(full_answer)
            elif kind == "tool_calls":
                if tool_placeholder is None:
                    tool_expander = st.expander("도구 호출 로그", expanded=False)
                    tool_placeholder = tool_expander.empty()

                tool_logs.append(
                    f"### Tool call\n\n"
                    f"- Tool name: `{item.tool_name}`\n\n"
                    f"- Input:\n\n"
                    f"```python\n{item.input}\n```"
                )
                tool_placeholder.markdown("\n\n---\n\n".join(tool_logs))

                tool_output = ""
                for delta in item.output_deltas:
                    tool_output += str(delta)
                    tool_placeholder.markdown(
                        "\n\n---\n\n".join(tool_logs)
                        + "\n\n### Tool output streaming\n\n"
                        + f"```text\n{tool_output}\n```"
                    )

                tool_logs.append(f"### Tool result\n\n```text\n{item.output}\n```")
                tool_placeholder.markdown("\n\n---\n\n".join(tool_logs))

    if full_answer:
        st.session_state.messages.append({"role": "assistant", "content": full_answer})
