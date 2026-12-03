import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

import os
os.environ["PATH"] += os.pathsep + "C:/github/do_it_ai_agent_2nd_easyspub/ffmpeg/bin"

def whisper_stt(
    audio_file_path: str,
    output_file_path: str="./output.csv"
):

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model_id = "openai/whisper-large-v3-turbo"

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        dtype=torch_dtype,
        device=device,
        return_timestamps=True,
        chunk_length_s=10,
        stride_length_s=2,
    )

        
    result = pipe(audio_file_path)
    df = whisper_to_dataframe(result, output_file_path)

    return result, df


def whisper_to_dataframe(
    result, 
    output_file_path: str
):
    start_end_text = []
    for chunk in result["chunks"]:
        start, end = chunk["timestamp"]
        start_end_text.append([start, end, chunk["text"]])

    import pandas as pd

    df = pd.DataFrame(start_end_text, columns=["start", "end", "text"])
    df.to_csv(output_file_path, index=False, sep="|", encoding="utf-8-sig")
    
    return df

if __name__ == "__main__":
    audio_file_path = "C:/github/do_it_ai_agent_2nd_easyspub/chap05/audio/싼기타_비싼기타.mp3"
    stt_output_file_path = "C:/github/do_it_ai_agent_2nd_easyspub/chap05/audio/싼기타_비싼기타.csv"
    
    result, df = whisper_stt(
        audio_file_path=audio_file_path,
        output_file_path=stt_output_file_path
    )

    print(df)