## 14-3 스스로 판단하고 결정하는 멀티에이전트 시스템

지금까지는 보고서가 완성도가 있는지를 사용자가 직접 판단해야 했습니다. 하지만 AI가 사용자에게 불완전한 상태로 가져오기 전에 스스로 검토를 하고 수정보완이 필요한 부분을 강화한 뒤 가져오면 좋겠습니다. 사람도 일필휘지로 쓴 보고서를 바로 제출하지는 않으니까요. 그래서 이번에는 AI가 스스로 보고서 내용을 검토하고 다음 작업을 지시하는 리뷰어 에이전트를 추가하겠습니다. 

지금까지 만들었던 코드를 조금 수정하면 됩니다. 우선 `Review`라는 파이단틱 클래스를 만들었습니다. 나중에 `response_format`으로 사용하기 위해서입니다. `Review` 클래스에는 AI가 보고서의 완성도가 충분해서 작업을 종료해도 좋을지를 담는 `is_complete`, 그리고 다음 작업이 무엇이 되어야 하는지 작성하는 `goto`, 마지막으로 수정이 필요하면 어떻게 수정하는 것이 좋을지 기술하는 `feedback` 이렇게 세가지의 필드를 만들어두었습니다. 리뷰 에이전트는 이 항목들을 채울 것이고, 이걸 이용해 랭그래프 흐름을 제어할 수 있습니다. 

이 리뷰 결과를 노드 간 공유할 수 있도록 `State`에 `review`를 추가했습니다. 

```python
# ... 생략 ...

class Review(BaseModel):                            # 색칠 시작
    is_complete: bool = Field(description="보고서가 충분히 완성도가 높은지 여부")
    goto: Literal[
        "communicator", "make_outline", "generate_report"
    ] = Field(description=(
        "다음에 수행할 작업을 판단한다. "
        "make_outline: 보고서 목차를 수정하거나 새로 작성해야 하는 경우, \n"
        "generate_report: 보고서를 작성하거나 수정해야 하는 경우, \n"
        "communicator: 보고서가 충분히 완성되어 외부와 소통할 준비가 된 경우"
    ))
    feedback: str = Field(description="보고서 완성도가 부족한 경우, 보고서에 대한 피드백 및 개선 제안한다. 완성도가 높다면 '보고서가 충분히 완성도가 높습니다.'라고 작성한다.")                                 # 색칠 끝


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    outline: NotRequired[dict | None]
    final_report: NotRequired[dict | None]
    review: NotRequired[dict | None]

# ... 생략 ...
```

이제 리뷰 에이전트 노드를 만들어봅시다. 이 노드는 반환 형식을 Command로 명시하고 있습니다. 시스템 프롬프트에 현재 보고서 내용 `report`를 주고, `response_format`은 방금 만든 `Review`로 하도록 했습니다. 완성도가 높으면 `is_complete`은 `True`로 반환할 것입니다. 완성도가 높다고 스스로 판단한 경우에는 "communicator" 에이전트로 보내면 됩니다. 가끔 AI가 실수로 `is_complete`가 True 인데도 goto를 다른 것으로 지명할 가능성을 차단하기 위해 `if`문으로 goto를 강제하도록 했습니다. 그렇지 않은 경우에는 Command의 goto를 통해 AI가 판단한대로 이동하게 됩니다. update를 통해 상태도 같이 업데이트합니다. 

```python
# ...  생략 ...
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
        update={"messages": messages}
    )

# ...  생략 ...
```

다음은 기존의 `generate_report`를 수정해서 리뷰를 반영할 수 있도록 하겠습니다. (1) 부분은 상태state의 리뷰review를 가져와서 내용이 있는 경우, 시스템 프롬프트에 넣어주기 위한 내용을 작성하도록 했습니다. 기존 보고서 버전을 보여주고, "이런 지적을 받았으니 이 부분을 개선하라"는 정보를 전달하기 위해서입니다. 만약 리뷰 내용이 없다면 그 내용은 전달하지 않게 됩니다. 이렇게 작성된 리뷰 정보는 (2)에서 시스템 프롬프트에 추가됩니다. 


```python

# ... 생략 ...
def generate_report(state: State) -> State:
    print("\ngenerate_report called------------------------------------")
    outline = state["outline"]

    review = state.get("review")            # (1) 색칠 시작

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
        feedback_info = ""                              # (1) 색칠 끝
    
    agent = create_agent(
        llm_model,
        system_prompt=(
            "너는 문화산업 분야에 대한 전문적인 보고서를 작성하는 컨설팅펌의 연구원이다. \n"
            "클라이언트의 요구사항을 바탕으로, 미리 작성된 목차에 맞는 전문적인 보고서를 작성해라.\n"
            f"보고서 목차: {outline}\n"
            "목차의 내용을 바탕으로 각 챕터별로 최소 100자 이상의 충분한 메시지가 담기도록 디테일한 보고서를 작성해라. 보고서 작성을 위해 적극적으로 인터넷을 활용하라.\n"

            f"{feedback_info}\n"        # 색칠

            "신뢰할만한 정보를 인터넷에서 수집하고 보고서 작성에 활용하고, 출처표시를 반드시 해라."
        ),
        tools=[tavily_search, get_current_time],
        response_format=Report
    )

    response = agent.invoke({
        "messages": state.get("messages", [])
    })

    # ... 생략 ...

    return {
        "final_report": report.model_dump(),
        "messages": [response_message],
    }

```

목차를 작성하는 `make_outline`은 조금 더 변화가 많습니다. 

(1) 우선 노드 함수의 반환값 스타일이 State가 아니라 Command로 바뀌었습니다. 원래 `make_outline`가 종료되면 엣지로 communicator 노드로 연결되어 있었습니다. 그러나 리뷰 에이전트가 목차부터 수정해야 한다고 판단하고 `goto`를 목차생성을 위한 make_outline으로 잡은 경우, 보고서을 개선 하기 전에 사용자에게 물어볼 필요가 없습니다. 따라서 리뷰 에이전트에 의해 make_outline 노드에 진입한 경우에는 바로 보고서 생성을 위한 `generate_report`로 넘어가도록 Command로 처리해주도록 개발했습니다.  

(2) 리뷰 결과를 가져옵니다. 

(3) 리뷰 결과를 시스템 프롬프트에 추가하기 위한 내용을 작성합니다. 

(4) 리뷰에 의해 목차 생성을 다시했다면, Command로 generate_report 노드로 이동시킵니다. 그렇지 않다면 communicator로 이동시킵니다. 어느 쪽으로 가든, 현재 상태는 업데이트 합니다. 

```python
# ... 생략 ...

def make_outline(state: State) -> Command[      # (1) 색칠 시작
    Literal["communicator", "generate_report"] 
]:                                              # (1) 색칠 끝
    current_outline = state.get("outline")
    review = state.get("review")            # (2)

    if current_outline is None:
        current_outline_info = "기존 목차는 없다."
    else:
        current_outline_info = (
            "기존 목차가 있다. 사용자가 수정을 요청했다면 이를 반영해야 한다.\n"
            f"{current_outline}"
        )

    if review and review.get("is_complete") is False:   # (3) 시작
        current_outline_info += (
            "자체 검토 결과 보고서 완성도가 낮아, 목차 수정을 요청했다. "
            "피드백을 반영하여 목차를 수정해야 한다."
            "====== Feedback ======\n"
            f"{review.get('feedback')}\n"
        )                                           # (3) 끝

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

    # ... 생략 ...

    response_message = AIMessage(
        content=(
            "다음과 같이 보고서 목차를 구성했습니다.\n\n"
            f"{outline}\n\n"
            "이 목차대로 보고서를 작성해도 될까요? "
            "수정할 부분이 있다면 말씀해 주세요."
        )
    )
    
    if state["review"] and state["review"]["goto"] == "make_outline":               # (4) 색칠 시작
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
        )                       # (4) 색칠 끝

# ... 생략 ...

```

노드 연결 구조도 변경합니다. `review_report` 노드를 추가하고, `generate_report` --> `communicator`로 연결되어 있던 엣지도 `review_report`로 변경합니다. 

```python
# ... 생략 ...
graph_builder = StateGraph(State)
graph_builder.add_node("define_next_work", define_next_work)
graph_builder.add_node("make_outline", make_outline)
graph_builder.add_node("generate_report", generate_report)
graph_builder.add_node("communicator", communicator)
graph_builder.add_node("review_report", review_report) # 색칠

graph_builder.add_edge(START, "define_next_work")
graph_builder.add_edge("make_outline", "communicator")
graph_builder.add_edge("generate_report", "review_report") # 색칠
graph_builder.add_edge("communicator", END)
# ... 생략 ...
```

사용자가 입력을 하는 경우에는 기존의 리뷰는 무시되어야 합니다. 따라서 `input_state`에서 `"review"`를 `None`으로 바꿔줍니다. 

```python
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
        "messages": [HumanMessage(content=user_input)],
        "review": None      # 색칠
    }                   
# ... 생략 ...
```

이렇게 만들어진 에이전트 구조는 다음과 같습니다.
![v06_self_review.png](./v06_self_review.png)

실행을 해보면, 보고서 작성 후, 리뷰 에이전트가 문제점을 지적하고 다시 보고서 작성을 지시가헥 됩니다. 

```
... 생략 ...
{"is_complete":false,"goto":"generate_report","feedback":"보고서는 초안 대비 상당히 개선되었고, 경영진에게 전달할 핵심 결론도 명확합니다. 특히 ‘프로구단 단독 인수·창단은 비권고, 기존 구단과의 파트너십 및 콘텐츠·MD 파일럿부터 추진’이라는 방향성은 JYP의 역량과 스포츠산업 특성을 고려할 때 타당합니다. 다만 최종 보고서로 완성됐다고 판단하기에는 일부 핵심 데이터의 신뢰성, 재무 가정의 근거, 종목별 비교의 정량성, 실행 계획의 구체성이 아직 부족합니다. 따라서 완성본이 아니라 추가 보완이 필요한 보고서로 판단합니다.\n\n1. 가장 큰 문제는 핵심 재무 데이터 검증입니다.\n- 보고서에는 JYP 2024년 연결 매출이 약 8,219억 원이라고 제시되어 있으나, 이 수치는 반드시 JYP 공식 IR, 감사보고서, 사업보고서 또는 DART 공시 기준으로 재확인해야 합니다. 경영진 보고서에서 회사 매출 규모는 투자 여력 판단의 출발점이므로 오류가 있으면 보고서 전체 신뢰도가 크게 낮아집니다.\n- 매출만 있고 영업이익, 영업이익률, 현금성 자산, 차입금, FCF, 투자 가능 여력 등 재무적 의사결정에 필요한 지표가 빠져 있습니다. 스포츠구단 진출 여부를 판단하려면 ‘얼마를 벌고 있는가’보다 ‘얼마까지 투자해도 본업 리스크가 없는가’를 보여줘야 합니다.\n\n2. 시장 데이터의 출처 신뢰도를 보강해야 합니다.\n- KBO 2024년 관중 1,088만7,705명 수치는 핵심 근거로 사용되고 있으므로 KBO 공식 발표, 한국프로스포츠협회, 문화체육관광부 등 1차 출처를 우선 인용하는 것이 바람직합니다.\n- ‘2025년 KBO 1,200만 명 이상 성장’, ‘2030 여성 팬 확대’, ‘배구 여성 팬덤’, ‘e스포츠 글로벌 팬덤’ 등은 전략 논리를 뒷받침하는 중요한 주장이나, 현재는 일부 보도자료·언론 기사 중심입니다. 관중 성별·연령 구조, SNS 언급량, MD 구매층, 시청률, 온라인 조회수 등 정량 근거를 추가해야 합니다.\n- 배구 관중 수치와 LCK 시청 지표도 각각 KOVO 공식 자료, Esports Charts 원문 등으로 확인하고, ‘시즌 전체 관중인지’, ‘정규리그 기준인지’, ‘피크 시청자인지’, ‘누적 시청 시간인지’를 명확히 구분해야 합니다
... 생략 ...
```

계속 스스로 수정을 하면서 만족할 때까지 작업을 이어나갑니다. 너무 반복 수행을 하는 것이 우려된다면, 무한히 루프를 돌지 않도록 state에 횟수를 기록하고, 일정 횟수 이상 반복하면 END로 빠져나오도록 설정하면 됩니다. 

이로서 스스로 판단하고 개선하는 멀티에이전트 시스템을 만들었습니다. 