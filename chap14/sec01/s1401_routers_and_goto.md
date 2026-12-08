## 14-1 다음 작업을 스스로 결정하는 라우터

13장에서 만들었던 보고서 작성 AI는 하나의 파이프라인처럼 구성되어 있습니다. 사용자가 주제를 정해주면, 1. 목차를 정하고, 2. 보고서를 생성합니다. 하지만 애초에 사용자의 요청이 애매모호해서 뭘 하라는 것인지 구체화가 필요한 경우도 있고, 목차가 작성된 이후에도 그 목차가 원하는 형태가 아닐 수도 있습니다. 이런 경우, 사용자에게 계속 진행할지 물어보고 의견을 구하거나, 아니면 더 나아가 스스로 검토를 하는 리뷰어 에이전트를 두고 문제를 해결했으면 좋겠다는 생각이 들게 됩니다. 

랭그래프의 라우터(router)는 이런 경우에 활용하기 위해 필요한 개념입니다. 라우터를 이용하면 상황에 따라 선택 가능한 여러가지 실행 경로 중에서 적절한 경로를 결정합니다. 이번에는 라우터를 어떻게 활용하는지 배워보겠습니다. 

### Do it! 실습: 가장 간단한 랭그래프 챗봇 만들기

천리길도 한걸음부터입니다. 라우터로 연결된 멀티에이전트 시스템을 만들기에 앞서, 가장 간단한 형태의 챗봇을 만들겠습니다. 저는 `v01_simple_node.py`라는 파이썬 파일을 만들었습니다. 

아래 코드는 이미 여러번 비슷한 형태로 봤던 형태입니다. 필요한 패키지들을 임포트 하고, 언어모델은 `init_chat_model`로 gpt-5.5를 쓰겠다고 선언했습니다. 

그리고 랭그래프에서 노드간 상태 공유를 위한 `state`도 TypeDict 형태로 선언했습니다. 이 안에는 대화 내용을 담기 위핸 `messages`만 선언했습니다. 여기에 사용한 `Annotated`는 파이썬의 `typing`에 있는 타입 힌트 기능입니다. 이렇게 해두면, 새로운 메시지가 생기면, 자동으로 `messages`에 추가하게 됩니다.

```python
# 필요 패키지 임포트 하고, 환경설정하기: v01_simple_node.py (1)

from langchain.messages import SystemMessage, HumanMessage
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict
from typing import Annotated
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
    "gpt-5.5",
    temperature=0,
    api_key=OPENAI_API_KEY,
)

# ===========================================================
# 상태 정의
# ============================================================

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# ... 계속 ...
```

> 한걸음더!
>
> Annotated는 파이썬의 `typing`에 있는 타입 힌트 기능입니다. 기본적인 형태는 다음과 같습니다. 
> ```
> Annotated[원래_타입, 추가정보]
> ```
> 여기서 실제 타입은 여전히 `int` 입니다. 즉, 타입 자체는 그대로지만, 여기에 부가 정보를 붙이는 기능입니다. 
> 이런 기능을 랭그래프에서는 `State` 의 타입을 읽으면서 `Annotated` 안에 있는 추가 정보를 확인하고, 활용합니다. 특히 여기서는 `add_messages`가 있기 때문에 새로운 값이 들어올 때, `add_messages`를 이용해서 기존 값에 추가하는 역할을 합니다. 

새로운 노드 `communicator`를 만들었습니다. 현재는 이 노드 하나밖에 없지만 이 노드가 앞으로 사용자와 의사소통을 하는 역할을 맡을 것입니다. 특별한 내용은 없습니다. 이 노드에서 할 역할을 시스템 프롬프트로 작성해주고, `llm_model.invoke()`에서 시스템 메시지와 현재 `state`에 저장되어 있는 "messages"를 붙여서 던져줍니다. 그렇게 나온 결과 `response`를 `state`의 `"messages"`에 업데이트하도록 했습니다.

```python
# 대화용 노드 만들기: v01_simple_node.py (2)
# ... 생략 ...
# ============================================================
# 노드 설정
# ============================================================
def communicator(state: State) -> State:
    print("communicator called ----------")
    
    system_prompt = (
        "너는 문화산업 분야에 대한 전문적인 보고서를 작성하는 컨설팅펌의 연구원이다. "
        "사용자에게 친절히 응대하라"
    )

    system_message = SystemMessage(
        content=system_prompt
    )

    response = llm_model.invoke([
        system_message,
        *state.get("messages", [])  
    ])

    return {"messages": [response]}
# ... 계속 ...
```
그 다음은 START --> communicator --> END 로 이루어진 매우 간단한 그래프를 만드는 단계입니다. 대화 내역을 자동으로 관리하기 위해 (1)과 같이 랭그래프에서 제공하는 `InMemorySaver()`를 활용했고, 여기서 활용할 "config"도 정의했습니다. (2)는  현재의 그래프 상태를 .png 파일로 저장하는 부분입니다. 

```python
# 그래프 정의하기: v01_simple_node.py (3)
# ... 생략 ...
# ============================================================
# 그래프 설정
# ============================================================

graph_builder = StateGraph(State)

graph_builder.add_node("communicator", communicator)

graph_builder.add_edge(START, "communicator")
graph_builder.add_edge("communicator", END)

graph = graph_builder.compile(
    checkpointer=InMemorySaver()
)                         # (1)

absolute_path = os.path.abspath(__file__)
graph.get_graph().draw_mermaid_png(output_file_path=absolute_path.replace('.py', '.png'))   # (2)

thread_config = {
    "configurable": {
        "thread_id": "some_unique_thread_id"
    }
}                           # (1)
# ... 계속 ...
```
이 부분이 실행될 때, 만들어진 그래프 모양은 아래처럼 단순합니다. 

![simple chatbot](./v01_simple_node.png)

이제 터미널에서 실행할 수 있도록 예전과 동일한 방식으로 만들었습니다. `stream_mode=["messages"]`로 했으니까 스트림 출력도 됩니다. 
```python
# 터미널에서 대화하기 위한 설정하기: v01_simple_node.py (4)
# ... 생략 ...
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
            print(msg.content, end="", flush=True)

    print("\n--------------------------------\n")
```

예전에 이미 많이 보여드렸던 구조의 코드이기 때문에 특이한 점은 별로 없습니다. 다만, `communicator`노드 안에서는 `llm_model.invoke()`로 되어 있는데, `for event in graph.stream()`으로 밖에서 하면 스트림 출력이 된다는 점을 확인해두세요.

실행을 해보니 의도대로 멀티턴 대화도 잘됩니다. 

```
User: 나는 제임스다.
communicator called ----------
안녕하세요, 제임스님.  
문화산업 분야 관련 조사·분석, 보고서 작성, 시장 동향 정리, 정책/기업 전략 수립 등 어떤 작업을 도와드리면 될까요?
--------------------------------

User: 내 이름은?
communicator called ----------
제임스님입니다.
--------------------------------
```

### Do it! 실습: 라우터 설정을 위한 .add_conditional_edges
이제 라우터를 사용하기 위해 다른 노드들을 추가해봅시다. 우리의 목표는 지금 만든 간단한 챗봇에 예전에 만들었던 보고서 만드는 에이전트들을 추가하는 것입니다. AI 시스템과 대화를 하면서 원하는 보고서 형태를 다듬을 수 있도록 만들겠습니다. 

(1) 우선 `Literal`을 임포트 합니다. `Literal`은 “이 변수에는 아무 문자열이나 올 수 있는 것이 아니라, 미리 정해놓은 값 중 하나만 올 수 있다”는 것을 타입으로 표현하는 기능입니다. 지금 코드에서는 (2)에서처럼 특히 라우터가 선택할 수 있는 경로를 제한하는 용도로 쓰이고 있습니다

(2) `NextWork`는 라우터가 다음 작업은 무엇을 할지, 노드를 선택할 때, 선택지 안에서만 고르도록 하기 위해 정의한 클래스입니다. 이 안에는 work만 있고, Literal 형식으로 "communicator", "make_outline", "generate_report"의 세가지 선택지만 제공됩니다. (4)에서 조금 더 설명하겠습니다. 

(3) `state`에서 목차 outline과 보고서 final_report를 관리하고 있어야, 노드들을 넘나들면서 현재 상황을 공유할 수 있습니다. 13장에서도 했던 예제죠. 

(4) `define_next_work`는 다음에 무슨 작업을 할지 정해주는 노드입니다. 이 함수(노드)의 리턴값은 `Literal["communicator", "make_outline", "generate_report"]`로 정의가 되어 있습니다. (4-1)은 현재 상태state의 목차 outline와 보고서 내용 final_report 가 어떤지 파악하고 문자열로 변환하는 내용입니다. 그 상태가 (4-2)로 전달되어서 시스템 프롬프트로 활용되어야 하기 때문입니다. 시스템 프롬프트에서는 어떤 경우에 "communicator", "make_outline", "generate_report" 를 선택해야하는지 조건을 알려주고 있습니다. (4-3)에서 `llm_model.with_structured_output(NextWork)`는 앞서 선언한 llm_model이 반드시 `NextWork` 형식으로 답변을 반환해야 한다고 강제하는 방식입니다. 이렇게 하면 `NextWork`가 TypedDict를 상속받아 만들어졌기 때문에 딕셔너리 형태로 `work`값을 가져올 수 있습니다. (4-4)는 목차가 제대로 완성되지 않았음에도 불구하고 사용자가 "보고서 작성해"라는 말을 하는 경우에 목차 작성을 건너뛰고 바로 generate_report 로 넘어가는 현상을 강제로 방지하기 위한 장치입니다. 목차의 길이가 충분히 길지 않으면 목차가 완성이 되지 않은 것으로 보고, 목차 생성 먼저 하는 것으로 강제하도록 했습니다. 




```python
# ... 생략 ...
from typing_extensions import TypedDict
from typing import Annotated, Literal               # 색칠 (1)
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
    "gpt-5.5",
    temperature=0,
    api_key=OPENAI_API_KEY,
)

# =========================================================== # (2) 색칠 시작 
# 모델 및 상태 정의
# ============================================================

class NextWork(TypedDict):
    work: Literal[
        "communicator",
        "make_outline",
        "generate_report"
    ]                                                          # (2) 색칠 끝

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    outline: str = ""                                           # (3) 색칠 시작
    final_report: str = ""                                      # (3) 색칠 끝

# ============================================================
# 노드 설정
# ============================================================
def define_next_work(state: State) -> Literal[                  # (4) 색칠 시작
    "communicator", "make_outline", "generate_report"
]:                                              
    """
    다음에 수행할 작업을 결정하는 노드입니다.

    Args:
        state (State): 현재 상태

    Returns:
        Literal["communicator", "make_outline", "generate_report"]: 다음에 수행할 작업
    """
    print("define_next_work called ----------")

    messages = state.get("messages", [])

    outline = state.get("outline", "")                          # (4-1) 시작
    report = state.get("final_report", "")                      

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
        )                                                       # (4-1) 끝


    system_message = SystemMessage(                             # (4-2) 시작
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
    )                                                           # (4-2) 끝

    llm_next_work = llm_model.with_structured_output(NextWork)  # (4-3) 시작

    next_work = llm_next_work.invoke([
        system_message,
        *messages
    ])                                                          

    print(f"\nNext work decision: {next_work['work']}\n")       # (4-3) 끝

    if next_work["work"] == "generate_report":                  # (4-4)
        if not outline or len(str(outline).strip()) < 30:
            print("generate_report를 선택했지만, 목차가 충분히 작성되지 않았습니다. make_outline로 이동합니다.")
            return "make_outline"

    return next_work['work']                                # (4) 색칠 끝

# ... 생략 ...
```

이제 목차를 생성하는 노드 `make_outline`과 보고서를 작성하는 노드 `generate_report`를 만들 차례입니다. 여기에는 13장에서 create_agent로 만들었던 에이전트들을 가져올 계획입니다. 하지만 당장은 router에 대한 경험을 빨리 하기 위해 이렇게 비어있는 상태로 놔두고 넘어가겠습니다. 언어모델을 태우지 않고, 하드코딩된 결과로 통과하게 만들었습니다. 

```python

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

```
전에 만들었던 communicator 노드는 시스템 프롬프트 내용을 강화했습니다. 현재 상태의 목차와 보고서의 전문을 주고, 사용자와 의사소통하게 하는 것이 주목적입니다. 시스템 프롬프트에서 `communicator` 노드는 직접 목차를 작성하거나 보고서 내용을 작성하는 역할을 수행하지 않아야 한다고 강조하고 있습니다. 

```python
def communicator(state: State) -> State:
    print("communicator called ----------")
    
    system_prompt = (
        "너는 문화산업 분야에 대한 전문적인 보고서를 작성하는 컨설팅펌의 연구원이다. "
        "현재 진행상태(목차, 보고서 원문)은 다음과 같다. \n"                    # 색칠 시작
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

        "보고서 본문까지 완성되었다면, 만족하는지 물어봐라."                # 색칠 끝
    )

    system_message = SystemMessage(
        content=system_prompt
    )

    response = llm_model.invoke([
        system_message,
        *state.get("messages", [])  
    ])

    return {"messages": [response]}
```

이제 노드와 엣지 구조를 변경할 차례입니다. 일단 두개의 노드 `make_outline`, `generate_report`를 추가했습니다. 그리고 `START`를 `define_next_work`과 `.add_conditional_edges`로 연결했습니다. `define_next_work` 에서 어떤 결과가 나오냐에 따라 다음 노드가 결정되도록 한 것입니다. 
```python

# ============================================================
# 그래프 설정
# ============================================================

graph_builder = StateGraph(State)

graph_builder.add_node("make_outline", make_outline)        # 색칠 시작
graph_builder.add_node("generate_report", generate_report)  # 색칠 끝
graph_builder.add_node("communicator", communicator)

graph_builder.add_conditional_edges(                        # 색칠 시작
    START,
    define_next_work,
    {
        "communicator": "communicator",
        "make_outline": "make_outline",
        "generate_report": "generate_report"
    }
)
graph_builder.add_edge("make_outline", "communicator")
graph_builder.add_edge("generate_report", "communicator")   # 색칠 끝
graph_builder.add_edge("communicator", END)

```

이렇게 만들어진 그래프는 아래와 같이 시작과 동시에 세개의 경로를 선택할 수 있게 되었습니다. 

![v02_router](./v02_router.png)

프로그램을 실행해보니, 보고서를 생성하려고 하는 모습을 볼 수 있습니다. 

```
User: 안녕? JYP가 스포츠 구단 운영 사업에 진출하면 어떨까? 경영진이 검토할 보고서 작성해줘. 
define_next_work called ----------
{"work":"generate_report"}
Next work decision: generate_report

generate_report를 선택했지만, 목차가 충분히 작성되지 않았습니다. make_outline로 이동합니다.
Generated outline: Sample Outline (make_outline 은 아직 구현되지 않았습니다.)
communicator called ----------
안녕하세요. JYP의 스포츠 구단 운영사업 진출 여부를 경영진이 검토할 수 있는 보고서로 작성하려면, 먼저 몇 가지 방향을 확인하면 좋겠습니다.

아래 사항을 알려주시면 보고서 기획에 맞춰 진행하겠습니다.

1. **검토 대상 스포츠 종목**  
   - 예: 축구, 야구, 농구, 배구, e스포츠, 복수 종목 비교 등

2. **진출 방식**  
   - 신규 구단 창단, 기존 구단 인수, 지분 투자, 운영 대행, 스폰서십 확대 중 어떤 방향을 염두에 두고 있나요?

3. **보고서의 핵심 목적**  
   - 사업성 검토  
   - 브랜드 확장 전략  
   - 팬덤/콘텐츠 시너지 분석  
   - 재무적 타당성 검토  
   - 리스크 검토  
   중 어디에 가장 중점을 둘까요?

4. **보고서 분량과 톤**  
   - 경영진 보고용 요약 보고서 형태인지, 상세 전략 보고서 형태인지 알려주세요.

5. **JYP 관점의 전제**  
   - “JYP엔터테인먼트가 직접 구단 운영사업에 진출”하는 시나리오로 보면 될까요, 아니면 “자회사 또는 합작법인을 통한 진출”까지 포함할까요?

답변 주시면 그에 맞춰 보고서 작성 방향을 잡겠습니다.
```

### Do It! 실습: Command 로 라우팅을 더 간단히 표현하기

지금은 라우팅을 위해 `.add_conditional_edges()`로 표현했지만, `Command`를 이용해 표현하는 방법도 있습니다. 
우선 `Command`를 임포트하고, `define_next_work` 함수의 반환값 형태로 Literal에서 Command로 바꿨습니다. 

이 Command는 랭그래프에서 제공하는 클래스로서, `goto`에 다음 넘어갈 노드를 정해주면, `.add_conditional_edges`를 사용하지 않고 간편하게 지정할 수 있습니다. 

```python

# ============================================================
# 노드 설정
# ============================================================
from langgraph.types import Command                         # 색칠 시작

def define_next_work(state: State) -> Command[
    Literal["communicator", "make_outline", "generate_report"]
]:                                                          # 색칠 끝
    """
    다음에 수행할 작업을 결정하는 노드입니다.

    Args:
        state (State): 현재 상태

    Returns:
        Literal["communicator", "make_outline", "generate_report"]: 다음에 수행할 작업
    """
    # ... 생략 ...

    if next_work["work"] == "generate_report":
        if not outline or len(str(outline).strip()) < 30:
            print("generate_report를 선택했지만, 목차가 충분히 작성되지 않았습니다. make_outline로 이동합니다.")

            return Command(                 # 색칠 시작
                goto="make_outline"
            )
            

    return Command(
        goto=next_work["work"]
    )                                       # 색칠 끝

```
기존에 `.add_conditional_edges`로 되어 있던 코드는 지웁니다. 대신, `define_next_work` 를 노드로 등록하고, START에서 `define_next_work` 로 연결하는 엣지를 만듭니다. `define_next_work`의 반환값이 `Command`이기 때문에, `make_outline`, `generate_report`, `communicator` 셋 중 하나로 연결해줄 것입니다. 

```python

graph_builder = StateGraph(State)
graph_builder.add_node("define_next_work", define_next_work)    # 색칠
graph_builder.add_node("make_outline", make_outline)
graph_builder.add_node("generate_report", generate_report)
graph_builder.add_node("communicator", communicator)

graph_builder.add_edge(START, "define_next_work")               # 색칠
graph_builder.add_edge("make_outline", "communicator")
graph_builder.add_edge("generate_report", "communicator")
graph_builder.add_edge("communicator", END)

graph = graph_builder.compile(
    checkpointer=InMemorySaver()
)

```

이렇게 만들어진 그래프를 도식화한 결과를 보면 `define_next_work`가 추가된 상태로 되어 있습니다. 동작에 차이는 없습니다. 

![with_command](./v03_goto.png)

