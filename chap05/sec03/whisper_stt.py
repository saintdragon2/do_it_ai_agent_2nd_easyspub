import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

from pyannote.audio import Pipeline
from dotenv import load_dotenv

import pandas as pd
import torch

import os
os.environ["PATH"] += os.pathsep + "C:/github/do_it_ai_agent_2nd_easyspub/ffmpeg/bin"

load_dotenv()
HUGGINGFACE_API_KEY = os.getenv('HUGGINGFACE_API_KEY')

def whisper_stt(
    audio_file_path: str,
    output_file_path: str = "../audio/output.csv"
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

    result = pipe(audio_file_path, generate_kwargs={"language": "ko", "task": "transcribe"})

    df = whisper_to_dataframe(result, output_file_path)

    return result, df

def whisper_to_dataframe(result, output_file_path):
    start_end_text = []
    for chunk in result["chunks"]:
        start, end = chunk["timestamp"]
        start_end_text.append([start, end, chunk["text"]])
    
    df = pd.DataFrame(start_end_text, columns=["start", "end", "text"])
    df.to_csv(output_file_path, index=False, sep="|", encoding="utf-8-sig")
    
    return df

def speaker_diarization(
    audio_file_path: str,
    output_rttm_file_path: str,
    output_csv_file_path: str
):
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=HUGGINGFACE_API_KEY
    )


    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
        print("Using CUDA.")
    else:
        print("CUDA is not available, using CPU.")

    diarization_pipeline = pipeline(audio_file_path, preload=True).speaker_diarization

    with open(output_rttm_file_path, "w", encoding="utf-8") as rttm:
        diarization_pipeline.write_rttm(rttm)

    
    df_rttm = pd.read_csv(
        output_rttm_file_path, # rttm 파일 경로
        sep=" ", # rttm 파일은 공백으로 구분됨
        header=None, # rttm 파일에는 헤더가 없음
        names=[
            "type",
            "file",
            "channel",
            "start",
            "duration",
            "c1",
            "c2",
            "speaker",
            "c3",
            "c4"
        ]
    )

    df_rttm['end'] = df_rttm['start'] + df_rttm['duration']

    df = df_rttm.sort_values("start").copy()
    df["group"] = df["speaker"].ne(df["speaker"].shift()).cumsum()

    df_merged = df.groupby("group", as_index=False).agg(
        speaker=("speaker", "first"),
        start=("start", "min"),
        end=("end", "max")
    )

    df_merged["duration"] = df_merged["end"] - df_merged["start"]
    df_merged = df_merged.drop(columns="group")

    df_merged.to_csv(
        output_csv_file_path,
        index=False,
        sep="|",
        encoding="utf-8"
    )

    return df_merged




if __name__ == "__main__":
    audio_file_path = "C:/github/do_it_ai_agent_2nd_easyspub/chap05/audio/싼기타_비싼기타.mp3"
    stt_output_file_path = "C:/github/do_it_ai_agent_2nd_easyspub/chap05/audio/싼기타_비싼기타.csv"
    rttm_file_path = "C:/github/do_it_ai_agent_2nd_easyspub/chap05/audio/싼기타_비싼기타.rttm"
    rttm_csv_file_path = "C:/github/do_it_ai_agent_2nd_easyspub/chap05/audio/싼기타_비싼기타_rttm.csv"
    
    # result, df = whisper_stt(audio_file_path, stt_output_file_path)

    df_rttm = speaker_diarization(
        audio_file_path,
        rttm_file_path,
        rttm_csv_file_path
    )

    print(df_rttm)