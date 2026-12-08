from tavily import TavilyClient
from typing import Literal, Union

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

    print(response)
    
    return response
