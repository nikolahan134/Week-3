from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="openai/whisper-base")

def trascribe(audio_file):
    result = asr(audio_file)
    return result["text"]