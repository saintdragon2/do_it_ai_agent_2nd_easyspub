import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ToolRetryMiddleware
from langchain_mcp_adapters.client import MultiServerMCPClient

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "file_examples"
load_dotenv()


async def get_mcp_tools():
    filesystem_client = MultiServerMCPClient(
        {
            "filesystem": {
                "transport": "stdio",
                "command": "npx.cmd" if sys.platform == "win32" else "npx",
                "args": [
                    "-y",
                    "@modelcontextprotocol/server-filesystem",
                    str(SAMPLE_DIR),
                ],
            }
        }
    )
    return await filesystem_client.get_tools()


def get_agent(tools):
    return create_agent(
        model="openai:gpt-6-luna",
        system_prompt=(
            "너는 지정된 실습 폴더를 관리하는 에이전트야. "
            "사용자의 요청에 따라 파일 목록을 확인하고 정리할 수 있다."
        ),
        tools=tools,
        middleware=[ToolRetryMiddleware(max_retries=3)],
    )


if __name__ == "__main__":
    tools = asyncio.run(get_mcp_tools())
    for tool in tools:
        print(tool)
    agent = get_agent(tools)
    response = asyncio.run(
        agent.ainvoke(
            {"messages": [
                {
                    "role": "user",
                    "content": (
                        "실습 폴더의 .docx, .xlsx, .pptx 문서를 찾아 "
                        "파일명에서 팀과 문서 유형을 파악해 목록을 요약해 줘. "
                        "문서 본문을 열거나 파일을 옮기지 말고, "
                        "실습 폴더에 파일_요약_정리.md로 저장해 줘."
                    ),
                }
            ]}
        )
    )
    for message in response["messages"]:
        message.pretty_print()

