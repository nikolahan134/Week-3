import os
from typing import Generator
from openai import OpenAI
from .base import BaseProvider
from dotenv import load_dotenv

class OpenAiProvider(BaseProvider):
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def generate(self, prompt: str, streaming = False) -> str | Generator[str, None, None]:
        response = self.client.chat.completions.create(model="gpt-4.1-mini", messages=[{"role": "system", "content": "you are a helpfull assistant"},
        {"role":"user", "content":prompt}], stream=streaming)
        if streaming:
            res=''
            for chunk in response:
                res+=chunk.choices[0].delta.content or ''
                yield res
        else:
             return response.choices[0].message.content