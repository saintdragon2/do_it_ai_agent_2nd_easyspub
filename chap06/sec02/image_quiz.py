from glob import glob
import json
from openai import OpenAI
from dotenv import load_dotenv
import os
import base64

load_dotenv()
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
# 함수에서 시도 횟수를 세므로 SDK의 자동 재시도는 끕니다.
client = OpenAI(api_key=OPENAI_API_KEY, max_retries=0)


# 이미지를 인코딩하는 함수
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def image_quiz(image_path, n_trial=0, max_trial=3):
    if n_trial >= max_trial:
        return "", False
    
    base64_image = encode_image(image_path)
    
    quiz_prompt = """
        제공한 이미지를 바탕으로, 다음과 같은 양식으로 퀴즈를 만들어 주세요.
        사진과 다른 설명을 (1)~(4) 중 하나만 만드세요. 나머지 세 설명은 사진에 보이는 내용으로 작성하세요.
        토익 듣기 평가 문제처럼 만들어 주세요.
        한국어 보기와 같은 순서로 영어 보기를 작성하세요. 영어는 Listening:으로 시작하고, 마지막에 정답:을 표시하세요.

        예시
        Q: 다음 이미지에 대한 설명 중 옳지 않은 것은 무엇인가요?
        - (1) 넓은 실내 행사장이 보입니다.
        - (2) 여러 사람이 테이블에 앉아 노트북을 사용합니다.
        - (3) 전광판에 ‘DIVE 2024 IN BUSAN’이라는 문구가 보입니다.
        - (4) 행사장은 야외에 있습니다.

        Listening: Which of the following descriptions is incorrect?
        - (1) A large indoor event venue is shown.
        - (2) Several people are seated at tables and using laptops.
        - (3) A screen reads 'DIVE 2024 IN BUSAN.'
        - (4) The event is taking place outdoors.
        
        정답: (4) 행사는 실내에서 열리고 있습니다.
    """

    messages = [{
        "role": "user",
        "content": [
            {
                "type": "input_text", 
                "text": quiz_prompt
            },
            {
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{base64_image}"
            },
        ],
        
    }]
    
    try:
        response = client.responses.create(
            model="gpt-6-luna", input=messages
        )
    except Exception as e:
        print(f"failed\n{e}")
        return image_quiz(image_path, n_trial + 1, max_trial)

    content = response.output_text
    _, listening, rest = content.partition("Listening:")
    english_text, answer, _ = rest.partition("정답:")
    if listening and answer and english_text.strip():
        return content, True
    return image_quiz(image_path, n_trial + 1, max_trial)



txt = ''
eng_dict = []
no = 1          
for g in glob('./chap06/images/*.jpg'):
    q, is_success = image_quiz(g)
    
    if not is_success:
        continue
    
    divider = f'## 문제 {no}\n\n'
    print(divider)                          
    
    txt += divider                          
    filename = os.path.basename(g)
    txt += f'![image]({filename})\n\n'
    
    # 문제 추가
    print(q)
    txt += q + '\n\n---------------------\n\n'  
    
    with open('./chap06/images/image_quiz_eng.md', 'w', encoding='utf-8') as f:    # 4
        f.write(txt)

    eng = q.partition("Listening:")[2].partition("정답:")[0].strip()
    eng_dict.append({
        "no": no, 
        "eng": eng,
        "img": filename
    })

    with open('./chap06/images/image_quiz_eng.json', 'w', encoding='utf-8') as f:
        json.dump(eng_dict, f, ensure_ascii=False, indent=4)
    
    no += 1
