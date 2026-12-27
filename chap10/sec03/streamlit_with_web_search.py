from datetime import datetime

import pytz
import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    ToolMessage,
)
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()
llm = ChatOpenAI(model="gpt-6-luna")


@tool
def get_current_time(timezone: str, location: str) -> str:
    """지정한 타임존과 지역의 현재 시각을 반환합니다."""
    try:
        tz = pytz.timezone(timezone)
    except pytz.UnknownTimeZoneError:
        return f"알 수 없는 타임존: {timezone}"
    now = datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
    result = f"{timezone} ({location}) 현재 시각 {now}"
    print(result)
    return result


@tool
def get_web_search(query: str, search_period: str) -> str:
    """웹 검색을 수행하는 함수.

    Args:
        query: 검색어.
        search_period: 검색 기간. w는 일주일, m은 한 달, y는 일 년.
    """
    print("-------- WEB SEARCH --------")
    print(query)
    print(search_period)
    try:
        results = DDGS().text(
            query, region="kr-kr", timelimit=search_period,
            max_results=5, backend="duckduckgo,yahoo",
        )
    except DDGSException:
        return "검색 결과를 가져오지 못했습니다."
    return ";\n".join(
        f"snippet: {r['body']}, title: {r['title']}, link: {r['href']}"
        for r in results
    )


tools = [get_current_time, get_web_search]
agent = create_agent(
    model=llm,
    system_prompt=(
        "웹 검색 결과를 바탕으로 질문에 공손히 답하고, "
        "사용한 출처 URL을 함께 제시하라."
    ),
    tools=tools,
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
