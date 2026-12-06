# from openai import OpenAI
import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# client = OpenAI(api_key=OPENAI_API_KEY)

llm = init_chat_model(
    model="gpt-6-luna", api_key=OPENAI_API_KEY, use_responses_api=True
)

# def get_ai_response(messages: list[dict]):
#     response = client.responses.create(
#         model="gpt-5.4",
#         input=messages,
#         reasoning={"effort": "none"},
#         text={"verbosity": "low"},
#     )
#     return response

messages = [
    {"role": "developer", "content": "너는 사용자를 도와주는 상담사야."},
]

while True:
    user_input = input("사용자: ")
    if user_input == "exit":
        break

    messages.append({"role": "user", "content": user_input})
    response = llm.invoke(messages)

    messages.append({"role": "assistant", "content": response.text})
    print("AI: ", response.text)
