from datetime import datetime

import pytz
import streamlit as st
import yfinance as yf
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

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


agent = create_agent(
    model="openai:gpt-6-luna",
    system_prompt="너는 친절한 도우미다. 존댓말로 공손히 답하라.",
    tools=[get_current_time, get_yf_stock_recommendations],
)

st.title("AI Agent with Streamlit")
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        # 도구 호출만 있는 AI 메시지는 답변으로 표시하지 않습니다.
        if message.text:
            with st.chat_message("assistant"):
                st.markdown(message.text)
    elif isinstance(message, ToolMessage):
        with st.chat_message("tool"):
            st.markdown(f"도구 실행 결과: `{message.name or 'tool'}`")
            st.code(str(message.content))
    else:
        content = getattr(message, "content", "")
        if content:
            with st.chat_message("assistant"):
                st.markdown(content)

user_input = st.chat_input("메시지를 입력하세요")
if user_input:
    user_message = HumanMessage(content=user_input)
    st.session_state.messages.append(user_message)
    with st.chat_message("user"):
        st.markdown(user_input)

    response_box = None
    streamed_text = ""
    final_messages_from_updates = []
    try:
        for chunk in agent.stream(
            {"messages": st.session_state.messages},
            stream_mode=["messages", "updates"],
            version="v2",
        ):
            if chunk["type"] == "messages":
                token, _ = chunk["data"]
                if isinstance(token, AIMessageChunk) and token.text:
                    if response_box is None:
                        response_box = st.chat_message("assistant").empty()
                    streamed_text += token.text
                    response_box.markdown(streamed_text)
            elif chunk["type"] == "updates":
                for update in chunk["data"].values():
                    if not isinstance(update, dict):
                        continue
                    for message in update.get("messages", []):
                        if not isinstance(message, (AIMessage, ToolMessage)):
                            continue

                        final_messages_from_updates.append(message)
                        if isinstance(message, AIMessage):
                            if message.text:
                                if response_box is None:
                                    response_box = st.chat_message("assistant").empty()
                                response_box.markdown(message.text)
                            response_box = None
                            streamed_text = ""
                        else:
                            with st.chat_message("tool"):
                                st.markdown(f"도구 실행 결과: `{message.name or 'tool'}`")
                                st.code(str(message.content))

        st.session_state.messages.extend(final_messages_from_updates)
        if streamed_text and not any(
            isinstance(m, AIMessage) and m.text == streamed_text
            for m in final_messages_from_updates
        ):
            st.session_state.messages.append(AIMessage(content=streamed_text))
    except Exception as e:
        st.error(f"오류가 발생했습니다: {e}")
